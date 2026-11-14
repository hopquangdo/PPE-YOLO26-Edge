"""Ties the scales of quantizers that read the same tensor, so the TensorRT INT8 engine has no extra re-quantization.

TensorRT builds the INT8 engine from the Q/DQ nodes of a QAT model exactly as they are placed [3]. A tensor quantized
twice with two different scales costs a re-quantization at each such place: extra Reformat and Pointwise layers that
eat the speed INT8 should bring [4]. Typical cases in YOLO26: a split half that feeds both a concat and a bottleneck's
first conv, the inputs of a concat and the conv reading it, and the input and output of a max-pool or upsample.

Groups are found by running the model once and following the tensors (``find_scale_groups``); every group then takes
the largest ``_amax`` (the calibrated range of [2]) in it. Pipeline position: QAT or PTQ checkpoint ->
``apply_scale_ties`` (this module) -> Q/DQ ONNX -> TensorRT engine.

    from ultralytics.qat.nvidia_tensorrt.qdq_ties import apply_scale_ties
    n_groups = apply_scale_ties(model, imgsz=960)   # called by scripts/3_quantize/tie_qat_scales.py

Needs CUDA and NVIDIA ``pytorch-quantization``.

References:
    [1] B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
        Inference", CVPR 2018. arXiv:1712.05877
    [2] H. Wu, P. Judd, X. Zhang, M. Isaev, P. Micikevicius, "Integer Quantization for Deep Learning Inference:
        Principles and Empirical Evaluation", arXiv:2004.09602, 2020.
    [3] NVIDIA, "TensorRT Developer Guide", section "Explicit Quantization" (Q/DQ placement).
    [4] NVIDIA, yolo_deepstream, yolov7_qat/doc/Guidance_of_QAT_performance_optimization.md.
        https://github.com/NVIDIA-AI-IOT/yolo_deepstream
"""

from __future__ import annotations

import torch
from pytorch_quantization import nn as quant_nn
from torch.overrides import TorchFunctionMode

from ultralytics.utils import LOGGER

_PASS_THROUGH = ("max_pool2d", "max_pool2d_with_indices", "interpolate", "upsample_nearest2d", "upsample_bilinear2d")
_SPLITS = ("split", "split_with_sizes", "chunk")
_CATS = ("cat", "concat", "concatenate")


class _Trace(TorchFunctionMode):
    """Records, in order, which tensor goes into which op and which comes out, by object identity."""

    def __init__(self, events: list, keep: list) -> None:
        super().__init__()
        self.events, self.keep = events, keep

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = getattr(func, "__name__", "")
        if name in _CATS and args and isinstance(args[0], (list, tuple)):
            self.events.append(("cat", [id(t) for t in args[0]], id(out)))
            self.keep.append((args[0], out))
        elif name in _SPLITS and args and isinstance(args[0], torch.Tensor) and isinstance(out, (list, tuple)):
            self.events.append(("pass", id(args[0]), [id(t) for t in out]))
            self.keep.append((args[0], out))
        elif name in _PASS_THROUGH and args and isinstance(args[0], torch.Tensor):
            outs = out if isinstance(out, (list, tuple)) else [out]
            self.events.append(("pass", id(args[0]), [id(t) for t in outs if isinstance(t, torch.Tensor)]))
            self.keep.append((args[0], out))
        return out


class _Groups:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.module: dict[int, torch.nn.Module] = {}

    def add(self, module) -> int:
        key = id(module)
        self.parent.setdefault(key, key)
        self.module[key] = module
        return key

    def find(self, key: int) -> int:
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> list[list[torch.nn.Module]]:
        by_root: dict[int, list] = {}
        for key in self.parent:
            by_root.setdefault(self.find(key), []).append(self.module[key])
        return [members for members in by_root.values() if len(members) > 1]


def _activation_quantizers(model: torch.nn.Module) -> dict[int, str]:
    """The enabled quantizers of activations (not of weights), by object id."""
    found = {}
    for name, module in model.named_modules():
        if isinstance(module, quant_nn.TensorQuantizer) and not module._disabled and "weight_quantizer" not in name:
            found[id(module)] = name
    return found


@torch.no_grad()
def find_scale_groups(model: torch.nn.Module, imgsz: int = 320, device: str | torch.device | None = None) -> list[list[torch.nn.Module]]:
    """Runs one dummy image through the model and returns the groups of quantizers that must share a scale."""
    device = device or next(model.parameters()).device
    names = _activation_quantizers(model)
    events: list = []
    keep: list = []
    handles = []

    def record(module, inputs, output):
        events.append(("q", module, id(inputs[0]), id(output)))
        keep.append((inputs[0], output))

    for module in model.modules():
        if id(module) in names:
            handles.append(module.register_forward_hook(record))
    was_training = model.training
    model.eval()
    try:
        with _Trace(events, keep):
            model(torch.zeros(1, 3, imgsz, imgsz, device=device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    groups = _Groups()
    origin: dict[int, list[int]] = {}  # tensor id -> the quantizers whose output it is (or passed through unchanged)
    readers: dict[int, int] = {}  # float tensor id -> first non-conv quantizer that reads it
    for event in events:
        kind = event[0]
        if kind == "q":
            _, module, tin, tout = event
            key = groups.add(module)
            for source in origin.get(tin, []):
                groups.union(source, key)  # re-quantizing a tensor that was quantized already
            if not names[id(module)].endswith("conv._input_quantizer"):
                # Two non-conv quantizers (concat, upsample, split, add) reading one float tensor share a scale, so the
                # producing conv can emit a single INT8 tensor (e.g. a C3k2 output read by both an upsample and a concat).
                if tin in readers:
                    groups.union(readers[tin], key)
                else:
                    readers[tin] = key
            origin[tout] = [key]
        elif kind == "pass":
            _, tin, outs = event
            for out in outs:
                origin[out] = origin.get(tin, [])
        elif kind == "cat":
            _, ins, out = event
            merged: list[int] = []
            for tin in ins:
                merged += origin.get(tin, [])
            for other in merged[1:]:
                groups.union(merged[0], other)  # what is concatenated shares one scale
            origin[out] = merged[:1] if merged else []
    return groups.groups()


@torch.no_grad()
def apply_scale_ties(model: torch.nn.Module, imgsz: int = 320, device=None) -> int:
    """Sets the scale of every group of quantizers to the largest in it. Returns the number of quantizers changed."""
    groups = find_scale_groups(model, imgsz, device)
    changed = 0
    for members in groups:
        scales = [m._amax for m in members if m._amax is not None]
        if not scales:
            continue
        largest = torch.stack([s.detach().float().reshape(-1).max() for s in scales]).max()
        for m in members:
            if m._amax is None:
                continue
            before = m._amax.detach().clone()
            m._amax.data.copy_(largest.to(m._amax.dtype).expand_as(m._amax))
            changed += int(not torch.equal(before, m._amax.detach()))
    LOGGER.info(f"[QAT-Yolo26] Scale ties: {len(groups)} groups of quantizers ({sum(len(g) for g in groups)} quantizers), {changed} changed.")
    return changed
