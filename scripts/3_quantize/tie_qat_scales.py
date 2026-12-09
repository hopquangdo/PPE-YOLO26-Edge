"""Ties the scales of a QAT checkpoint (see ultralytics/qat/nvidia_tensorrt/qdq_ties.py) and exports its Q/DQ ONNX.

    python scripts/3_quantize/tie_qat_scales.py --checkpoint runs/.../weights/best.pt --out-ckpt tied.pt --out-onnx tied.onnx

Needs CUDA and NVIDIA ``pytorch-quantization`` (same environment as qat.py). The ONNX has a dynamic batch, so one TensorRT
engine serves the cameras of a node. Run it before and after tying and compare the engines (``trtexec --exportLayerInfo``):
the number of Reformat and Pointwise layers should drop.

Example output (runs/ppe9/6_bench/exp_f6_B_kd_qat.log, branch B QAT checkpoint):
    quantizers whose scale changed: 25
    Saved .../f6_B_kd_qat.onnx, QuantizeLinear=213, DequantizeLinear=213
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
import torch
from pytorch_quantization import nn as quant_nn
from pytorch_quantization import quant_modules

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.qat.nvidia_tensorrt.qdq_ties import apply_scale_ties  # noqa: E402
from ultralytics.qat.nvidia_tensorrt.quant_ops_pruned_yolo26 import quant_module_change_pruned_yolo26  # noqa: E402


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="QAT checkpoint from qat.py")
    parser.add_argument("--out-ckpt", default=None, help="where to save the checkpoint with tied scales (default: not saved)")
    parser.add_argument("--out-onnx", required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--tie-imgsz", type=int, default=320, help="size of the dummy image the tensors are followed with")
    parser.add_argument("--no-tie", action="store_true", help="export without tying the scales (for the 'before' engine)")
    parser.add_argument("--no-patch", action="store_true", help="do not restore the quantized forwards (the old export: only the convs are quantized)")
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main(opt):
    quant_modules.initialize()  # the pickled model references Quant* classes
    ckpt = torch.load(opt.checkpoint, map_location="cpu", weights_only=False)
    key = "ema" if ckpt.get("ema") is not None else "model"
    model = ckpt[key].float().to(opt.device).eval()
    print(f"parameters {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M")
    if not opt.no_patch:
        # The quantized forwards of Split/Concat/Add/Upsample are set on the classes, which a checkpoint does not keep: without
        # this the export has Q/DQ only around the convs, not the graph the QAT was trained with.
        quant_module_change_pruned_yolo26(model)
    if not opt.no_tie:
        changed = apply_scale_ties(model, imgsz=opt.tie_imgsz, device=opt.device)
        print(f"quantizers whose scale changed: {changed}")
        if opt.out_ckpt:
            ckpt[key] = model
            torch.save(ckpt, opt.out_ckpt)
            print(f"saved {opt.out_ckpt}")
    for m in model.modules():
        if hasattr(m, "export"):  # Detect head: inference output only
            m.export = True
    quant_nn.TensorQuantizer.use_fb_fake_quant = True  # emit QuantizeLinear/DequantizeLinear
    dummy = torch.zeros(2, 3, opt.imgsz, opt.imgsz, device=opt.device)
    with torch.no_grad():
        model(dummy)
        torch.onnx.export(
            model, dummy, opt.out_onnx, opset_version=opt.opset, input_names=["images"], output_names=["output0"],
            dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}}, do_constant_folding=True, dynamo=False,
        )  # fmt: skip
    quant_nn.TensorQuantizer.use_fb_fake_quant = False
    graph = onnx.load(opt.out_onnx)
    onnx.checker.check_model(graph)
    n_q = sum(n.op_type == "QuantizeLinear" for n in graph.graph.node)
    n_dq = sum(n.op_type == "DequantizeLinear" for n in graph.graph.node)
    print(f"Saved {opt.out_onnx}, QuantizeLinear={n_q}, DequantizeLinear={n_dq}")


if __name__ == "__main__":
    main(parse_opt())
