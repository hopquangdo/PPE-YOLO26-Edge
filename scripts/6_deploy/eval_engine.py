"""Accuracy of a built TensorRT engine on the pooled test set: checks that the engine keeps the mAP of its checkpoint.

    python scripts/6_deploy/eval_engine.py runs/deploy/engines/A_int8.engine --out runs/deploy/eval/A_int8.json

The report's accuracy tables come from the checkpoints (4_eval/eval_sets.py, --no-fuse for QAT); this script only confirms
that building the engine did not lose accuracy. Batch 1 because the engine's profile is 1..8 and the GPU may be shared.

Output format (printed and written to --out):
    {"engine": <file name>, "split": "test", "mAP50": ..., "mAP50-95": ..., "per_class_mAP50": {<class>: ..., ...}}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("engine")
    p.add_argument("--data", default="dataset/ppe9/ppe-all.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path, default=None)
    o = p.parse_args()

    r = YOLO(o.engine, task="detect").val(data=o.data, split=o.split, imgsz=o.imgsz, batch=1, device=o.device,
                                          plots=False, verbose=False)
    res = {"engine": Path(o.engine).name, "split": o.split, "mAP50": round(float(r.box.map50), 4),
           "mAP50-95": round(float(r.box.map), 4), "per_class_mAP50": {r.names[i]: round(float(v), 4) for i, v in
                                                                         zip(r.box.ap_class_index, r.box.ap50)}}
    print(json.dumps(res))
    if o.out:
        o.out.parent.mkdir(parents=True, exist_ok=True)
        o.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
