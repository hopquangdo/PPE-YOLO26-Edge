"""Choose the deployment confidence threshold from one validation pass: the conf that maximises F1.

    python scripts/4_eval/find_conf.py runs/deploy/engines/A_int8.engine --out runs/eval/conf_A_int8.json
    python scripts/4_eval/find_conf.py weights/ppe/best.pt --split val

Validation runs at conf=0.001, so the P/R/F1-vs-confidence curves (1000 points on [0, 1]) cover every threshold;
the script reads them from metrics.box instead of re-running val per threshold. mAP does not depend on the threshold,
so F1 is the criterion. Pick the threshold on val, then report P/R/F1 at that threshold on test (--at).

Prints:
    1. the global conf of max mean F1 (same smoothing as Ultralytics) with mean P/R/F1 there;
    2. per-class best conf with its P/R/F1, for per-class thresholds;
    3. a sweep table of mean P/R/F1 at --grid thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import smooth  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", help=".pt or .engine")
    p.add_argument("--data", default="dataset/ppe9/ppe-all.yaml")
    p.add_argument("--split", default="val", help="choose the threshold on val, not test")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--no-fuse", action="store_true", help="for QAT checkpoints")
    p.add_argument("--grid", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6])
    p.add_argument("--at", type=float, default=None, help="also report P/R/F1 at this fixed conf (e.g. chosen on val)")
    p.add_argument("--out", type=Path, default=None)
    o = p.parse_args()

    is_engine = o.model.endswith(".engine")
    model = YOLO(o.model, task="detect")
    if o.no_fuse:
        model.fuse = lambda *a, **k: model  # keep QAT quantizers intact
    r = model.val(data=o.data, split=o.split, imgsz=o.imgsz, batch=1 if is_engine else o.batch, device=o.device,
                  conf=0.001, plots=False, verbose=False)

    b = r.box
    px = np.asarray(b.px)
    P, R, F = (np.asarray(x) for x in (b.p_curve, b.r_curve, b.f1_curve))  # (n_cls_present, 1000)
    names = [r.names[int(c)] for c in b.ap_class_index]

    def at(conf: float) -> dict:
        i = int(np.abs(px - conf).argmin())
        return {"conf": round(float(px[i]), 3), "P": round(float(P[:, i].mean()), 4),
                "R": round(float(R[:, i].mean()), 4), "F1": round(float(F[:, i].mean()), 4)}

    gi = int(smooth(F.mean(0), 0.1).argmax())
    best = at(float(px[gi]))
    per_class = {}
    for k, n in enumerate(names):
        i = int(smooth(F[k], 0.1).argmax())
        per_class[n] = {"conf": round(float(px[i]), 3), "P": round(float(P[k, i]), 4),
                        "R": round(float(R[k, i]), 4), "F1": round(float(F[k, i]), 4)}
    sweep = [at(c) for c in o.grid]

    res = {"model": Path(o.model).name, "split": o.split, "mAP50": round(float(b.map50), 4),
           "best_global": best, "per_class": per_class, "sweep": sweep}
    if o.at is not None:
        res["fixed"] = at(o.at)

    print(f"\n{res['model']} [{o.split}]  mAP50={res['mAP50']}")
    print(f"Best global conf = {best['conf']}  P={best['P']}  R={best['R']}  F1={best['F1']}")
    if o.at is not None:
        f = res["fixed"]
        print(f"At conf {f['conf']}: P={f['P']}  R={f['R']}  F1={f['F1']}")
    print("\nPer-class best conf:")
    w = max(len(n) for n in names)
    for n, v in per_class.items():
        print(f"  {n:<{w}}  conf={v['conf']:.3f}  P={v['P']:.4f}  R={v['R']:.4f}  F1={v['F1']:.4f}")
    print("\nSweep:   conf      P       R      F1")
    for s in sweep:
        print(f"        {s['conf']:.3f}  {s['P']:.4f}  {s['R']:.4f}  {s['F1']:.4f}")

    if o.out:
        o.out.parent.mkdir(parents=True, exist_ok=True)
        o.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
