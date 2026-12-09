"""Score checkpoints on val + test of several evaluation sets and write ``summary/<name>.csv`` and ``per_class/<name>.csv``.

    python scripts/4_eval/eval_sets.py --name dense-n --model runs/.../best.pt \
        --eval all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml --out runs/exp16

Example output (runs/ppe9/0_base/n-sho/summary.csv has the same columns; metrics rounded to 4 decimals):
    summary/<name>.csv    model,dataset,split,mAP50,mAP50-95,precision,recall,params_M,GFLOPs,size_MB
                          n-sho,all,val,0.6792,0.3953,0.7161,0.6513,2.50731,13.0197,5.1644
                          n-sho,all,test,0.6389,0.3754,0.7026,0.5983,2.50731,13.0197,5.1644
    per_class/<name>.csv  model,dataset,split,class_id,AP50,AP50-95 (one row per class and split)
    DONE <name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--eval", nargs="+", required=True, help="name=yaml pairs")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--out", required=True)
    p.add_argument("--no-fuse", action="store_true", help="QAT checkpoints: fuse() breaks the fake-quant path")
    o = p.parse_args()
    out = Path(o.out)
    (out / "summary").mkdir(parents=True, exist_ok=True)
    (out / "per_class").mkdir(parents=True, exist_ok=True)

    model = YOLO(o.model)
    if o.no_fuse:
        model.model.fuse = lambda *a, **k: model.model
    params_m = sum(x.numel() for x in model.model.parameters()) / 1e6
    gflops = get_flops(model.model, o.imgsz)
    size_mb = Path(o.model).stat().st_size / 2**20
    rows, pc_rows = [], []
    for pair in o.eval:
        ds, yaml_file = pair.split("=", 1)
        for split in ("val", "test"):
            r = model.val(data=yaml_file, split=split, imgsz=o.imgsz, batch=o.batch, device=o.device, plots=False,
                          verbose=False)
            rows.append({"model": o.name, "dataset": ds, "split": split, "mAP50": r.box.map50, "mAP50-95": r.box.map,
                         "precision": r.box.mp, "recall": r.box.mr, "params_M": params_m, "GFLOPs": gflops,
                         "size_MB": size_mb})
            for i, c in enumerate(r.box.ap_class_index):
                pc_rows.append({"model": o.name, "dataset": ds, "split": split, "class_id": int(c),
                                "AP50": float(r.box.ap50[i]), "AP50-95": float(r.box.ap[i])})
    pd.DataFrame(pc_rows).to_csv(out / "per_class" / f"{o.name}.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary" / f"{o.name}.csv", index=False)  # written last = step finished
    print("DONE", o.name)


if __name__ == "__main__":
    main()
