"""Export a QAT checkpoint (scripts/3_quantize/qat.py) to ONNX with Q/DQ nodes for TensorRT INT8.

Needs CUDA + NVIDIA ``pytorch-quantization`` (same environment as qat.py).

Example:
    python scripts/3_quantize/export_qat_onnx.py --checkpoint runs/exp06/train/qat/weights/best.pt --imgsz 1280

Output format:
    Saved <checkpoint dir>/<name>.onnx (<size> MB), QuantizeLinear=<count>, DequantizeLinear=<count>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file lives in scripts/<step>/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pytorch_quantization import nn as quant_nn
from pytorch_quantization import quant_modules


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="QAT checkpoint from qat.py")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=13, help="Q/DQ per-channel needs opset >= 13")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=str, default=None, help="default: <checkpoint>.onnx")
    return parser.parse_args()


def main(opt):
    quant_modules.initialize()  # the pickled model references Quant* classes
    ckpt = torch.load(opt.checkpoint, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().to(opt.device).eval()
    for m in model.modules():
        if hasattr(m, "export"):  # Detect head: inference output only
            m.export = True
    quant_nn.TensorQuantizer.use_fb_fake_quant = True  # emit QuantizeLinear/DequantizeLinear
    out = Path(opt.out) if opt.out else Path(opt.checkpoint).with_suffix(".onnx")
    dummy = torch.zeros(1, 3, opt.imgsz, opt.imgsz, device=opt.device)
    with torch.no_grad():
        model(dummy)  # dry run
        torch.onnx.export(
            model, dummy, str(out), opset_version=opt.opset, input_names=["images"], output_names=["output0"],
            do_constant_folding=True, dynamo=False,
        )  # fmt: skip
    quant_nn.TensorQuantizer.use_fb_fake_quant = False

    import onnx

    graph = onnx.load(str(out))
    onnx.checker.check_model(graph)
    n_q = sum(n.op_type == "QuantizeLinear" for n in graph.graph.node)
    n_dq = sum(n.op_type == "DequantizeLinear" for n in graph.graph.node)
    print(f"Saved {out} ({out.stat().st_size / 2**20:.2f} MB), QuantizeLinear={n_q}, DequantizeLinear={n_dq}")


if __name__ == "__main__":
    main(parse_opt())
