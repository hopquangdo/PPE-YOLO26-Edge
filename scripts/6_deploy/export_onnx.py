"""Export a non-QAT checkpoint (baseline YOLO26n, dense or pruned FP32) to ONNX for a TensorRT FP16/PTQ engine.

QAT checkpoints do NOT go through here: use scripts/3_quantize/tie_qat_scales.py (Q/DQ ONNX with tied scales).

    python scripts/6_deploy/export_onnx.py --weights weights/ppe9/baseline.pt --out runs/deploy/onnx/base_fp16.onnx

The ONNX has input "images" with a dynamic batch, so build_engine.py can make one engine for batch 1 to 16.

Output: "ONNX <path of the written file>".
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True, help="path of the .onnx to write")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--opset", type=int, default=13)
    o = p.parse_args()

    src = YOLO(o.weights).export(format="onnx", imgsz=o.imgsz, dynamic=True, simplify=True, opset=o.opset, batch=8)
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), out)
    print(f"ONNX {out}")


if __name__ == "__main__":
    main()
