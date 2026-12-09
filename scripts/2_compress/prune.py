"""Structured channel pruning of a sparsity-trained YOLO26 by a global BatchNorm-gamma threshold [1].

Channels whose |gamma| is below the global threshold set by ``--prune-ratio`` are removed; every layer keeps at least
``--min-keep`` channels and ``--min-keep-frac`` of its width. With ``--round-to K`` the kept count is rounded up to a
multiple of K (8 = FP16 tile, 32 = INT8 tile), each half of a split layer on its own, so the engine has no padded
tiles. The result is a smaller model built from the *Pruned module classes (yolo26-pruned.yaml,
``DetectionModelPruned``) with the surviving weights copied in, saved with its ``maskbndict`` as
``<save-dir>/yolo26_pruned.pt``. The Detect head is not pruned unless ``--prune-head``.

Pipeline position: train_sparsity.py -> prune (this script) -> check_prune.py -> distill.py or finetune.py.

    python scripts/2_compress/prune.py --weights runs/.../n-sparsity/weights/last.pt --model-size n \
        --prune-ratio 0.5 --round-to 32 --save-dir runs/.../prune/p50

References:
    [1] Z. Liu et al., "Learning Efficient Convolutional Networks through Network Slimming", ICCV 2017.
        arXiv:1708.06519

Example output (runs/ppe9/2_prune/A/p50.log, branch A, --prune-ratio 0.5 --round-to 32; table shortened):
    Prune ratio 0.500, gamma threshold 0.0001, floor max(8, 10%) channels per layer
    |   layer                    |   origin   |   remaining   |
    |   model.6.cv1.bn           |   128      |   96          |
    |   model.7.bn               |   256      |   96          |
    |   model.8.cv1.bn           |   256      |   96          |
    Model summary: 260 layers, 1,696,046 parameters, 1,696,046 gradients, 5.0 GFLOPs
    Folded pruned-channel constants into 22 BatchNorm layers
    Transferred: 126 Conv2d, 114 BatchNorm2d
    Saved <save-dir>/yolo26_pruned.pt
    Params: 2.507M -> 1.696M (32.4% reduction)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import warnings
from pathlib import Path

import torch
import yaml
from torch import nn

warnings.filterwarnings("ignore")

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]  # repo root (this file lives in scripts/<step>/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # must run before the ultralytics imports below

from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules import Concat, Conv
from ultralytics.nn.modules.block import Bottleneck, C2PSA, C3k, C3k2
from ultralytics.nn.modules.block_pruned import (
    C2PSAPruned,
    C3k2AttnPruned,
    C3k2C3kPruned,
    C3k2Pruned,
    SPPFPruned,
)
from ultralytics.nn.modules.head_pruned import DetectPruned
from ultralytics.utils.prune_utils import build_ignore_bn_set
from ultralytics.nn.tasks_pruned import DetectionModelPruned
from ultralytics.utils import colorstr
from ultralytics.utils.prune_utils import build_ignore_bn_set


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True, help="sparsity-trained .pt")
    parser.add_argument(
        "--cfg",
        type=str,
        default=str(ROOT / "ultralytics/cfg/models/26/yolo26-pruned.yaml"),
        help="pruned architecture yaml (template)",
    )
    parser.add_argument("--model-size", type=str, default="n", choices=list("nsmlx"))
    parser.add_argument("--prune-ratio", type=float, default=0.05)
    parser.add_argument("--save-dir", type=str, default=str(ROOT / "weights"))
    parser.add_argument("--min-keep", type=int, default=8, help="keep at least this many channels in every pruned layer")
    parser.add_argument("--min-keep-frac", type=float, default=0.1, help="... and at least this fraction of the layer")
    parser.add_argument(
        "--round-to",
        type=int,
        default=0,
        help="round each layer's kept channels up to a multiple of K (8 = FP16 tile, 32 = INT8 tile); 0 = off",
    )
    parser.add_argument(
        "--round-mode",
        choices=["half", "total"],
        default="half",
        help="layers whose output is split in two (C3k2/C2PSA cv1): round each half to K (half) or only the total (total)",
    )
    parser.add_argument(
        "--prune-head",
        action="store_true",
        help="also prune the Detect head; off by default because one2one_cv2/cv3 (the inference branch) are built as "
        "copies of cv2/cv3 and would be cut with the one2many masks",
    )
    return parser.parse_args()


def _build_pruned_yaml_template(model_size: str) -> dict:
    """Load yolo26-pruned.yaml template and set scale."""
    cfg_path = ROOT / "ultralytics/cfg/models/26/yolo26-pruned.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    d["scale"] = model_size
    return d


def main(opt):
    weights, prune_ratio, cfg_path, model_size, save_dir = (
        opt.weights,
        opt.prune_ratio,
        opt.cfg,
        opt.model_size,
        opt.save_dir,
    )
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = AutoBackend(weights, fuse=False)
    model.eval()

    # ---- Step 1: collect BN + ignore / chunk lists ---------------------------------
    bn_dict = {}
    ignore_bn_set = build_ignore_bn_set(model.model)
    chunk_bn_list = []

    for name, module in model.model.named_modules():
        if isinstance(module, Bottleneck) and not module.add:
            parent = name.rsplit(".", 2)[0]
            chunk_bn_list.append(f"{parent}.cv1.bn")
        if isinstance(module, C3k2):
            chunk_bn_list.append(f"{name}.cv1.bn")
        if isinstance(module, C2PSA):
            chunk_bn_list.append(f"{name}.cv1.bn")
        if isinstance(module, nn.BatchNorm2d):
            bn_dict[name] = module

    missing_ignore = [n for n in ignore_bn_set if n not in bn_dict]
    if missing_ignore:
        print(f"INFO: {len(missing_ignore)} ignore-list entries not in model (harmless): {missing_ignore}")
    ignore_bn_set = {n for n in ignore_bn_set if n in bn_dict}
    if not opt.prune_head:
        detect_prefix = f"model.{len(model.model.model) - 1}."
        ignore_bn_set |= {n for n in bn_dict if n.startswith(detect_prefix)}
    # SPPF with shortcut adds its input back (y + x): the layer feeding it must keep all channels, otherwise
    # SPPFPruned silently turns the residual off (add = cv1in == cv2out). build_ignore_bn_set only protects SPPF.cv2.
    for i, layer in enumerate(model.model.model):
        if type(layer).__name__ == "SPPF" and getattr(layer, "add", False) and layer.f == -1:
            ignore_bn_set |= {n for n in (f"model.{i - 1}.cv2.bn", f"model.{i - 1}.bn") if n in bn_dict}
    # A residual Bottleneck needs its input (the split of the enclosing C3k2/C3k cv1) unpruned. build_ignore_bn_set
    # derives that parent by position, which misses Bottlenecks nested one level deeper (C3k2 attn: m.0 = Sequential(
    # Bottleneck, PSABlock)) and points at a non-existent "model.22.m.cv1.bn". Walk up to the real enclosing block.
    named = dict(model.model.named_modules())
    for name, m in named.items():
        if isinstance(m, Bottleneck) and m.add:
            parts = name.split(".")
            for j in range(len(parts) - 1, 0, -1):
                anc = ".".join(parts[:j])
                if isinstance(named.get(anc), (C3k2, C3k)) and f"{anc}.cv1.bn" in bn_dict:
                    ignore_bn_set.add(f"{anc}.cv1.bn")
                    break

    bn_dict = {k: v for k, v in bn_dict.items() if k not in ignore_bn_set}

    # ---- Step 2–5: global threshold + per-layer floor --------------------------------
    # The old rule capped the global ratio at "the smallest per-layer max |gamma|", so a single layer whose gammas all
    # collapsed to ~0 during sparsity training (model.8.m.0.cv2 in exp07) forced the threshold to 0 and the ratio to
    # 13%. Instead the global threshold is applied as asked and every layer keeps a floor of its largest channels.
    sorted_bn = torch.sort(torch.cat([m.weight.data.abs().cpu() for m in bn_dict.values()]))[0]
    thre = sorted_bn[int(len(sorted_bn) * prune_ratio)]
    print(f"Prune ratio {colorstr(f'{prune_ratio:.3f}')}, gamma threshold {colorstr(f'{thre:.4f}')}, "
          f"floor max({opt.min_keep}, {opt.min_keep_frac:.0%}) channels per layer")  # fmt: skip

    def layer_mask(name, gamma):
        g = gamma.abs()
        floor = min(g.numel(), max(opt.min_keep, math.ceil(opt.min_keep_frac * g.numel())))
        keep = max(int(g.ge(thre).sum().item()), floor)
        if opt.round_to > 0 and opt.round_mode == "half" and name in chunk_bn_list and g.numel() % 2 == 0:
            # Chunked layer (C3k2/C2PSA cv1): its output is split into two halves that take different paths, so each half
            # is rounded to K on its own. Rounding only the total leaves e.g. 25 + 39 channels: the split falls inside an
            # INT8 32-channel block and TensorRT has to copy the tensors at the split and the concat (extra Reformat layers).
            mask = torch.zeros_like(g)
            h = g.numel() // 2
            for lo in (0, h):
                gh = g[lo:lo + h]
                fl = min(h, max(opt.min_keep, math.ceil(opt.min_keep_frac * h)))
                kh = max(int(gh.ge(thre).sum().item()), fl)
                kh = min(math.ceil(kh / opt.round_to) * opt.round_to, h)
                mask[lo + gh.topk(kh).indices] = 1.0
            return mask
        if opt.round_to > 0:
            keep = min(math.ceil(keep / opt.round_to) * opt.round_to, g.numel())
        elif name in chunk_bn_list and keep % 2 == 1:
            keep = min(keep + 1, g.numel())  # chunked layers need an even channel count
        mask = torch.zeros_like(g)
        mask[g.topk(keep).indices] = 1.0
        return mask

    # ---- Step 6: pruned yaml (module names already *Pruned) ------------------------
    with open(cfg_path, encoding="utf-8") as f:
        base_yaml = yaml.safe_load(f)
    pruned_yaml = _build_pruned_yaml_template(model_size)
    pruned_yaml["nc"] = model.model.nc
    pruned_yaml["end2end"] = base_yaml.get("end2end", True)
    pruned_yaml["reg_max"] = base_yaml.get("reg_max", 1)

    # ---- Step 7: masks -------------------------------------------------------------
    print("=" * 94)
    print(f"|\t{'layer':<25}{'|':<10}{'origin':<20}{'|':<10}{'remaining':<20}|")
    maskbndict = {}
    for name, module in model.model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            origin = module.weight.data.shape[0]
            remaining = origin
            mask = torch.ones(origin)
            if name not in ignore_bn_set:
                mask = layer_mask(name, module.weight.data.cpu())
                remaining = int(mask.sum().item())
            maskbndict[name] = mask
            print(f"|\t{name:<25}{'|':<10}{origin:<20}{'|':<10}{remaining:<20}|")
    print("=" * 94)

    # ---- Step 8: build pruned model ------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pruned_model = DetectionModelPruned(maskbndict=maskbndict, cfg=pruned_yaml, ch=3).to(device)
    pruned_model.eval()
    org_named = dict(model.model.named_modules())
    lost = [n for n, m in pruned_model.named_modules()
            if hasattr(m, "add") and n in org_named and bool(getattr(org_named[n], "add", False)) != bool(m.add)]  # fmt: skip
    assert not lost, f"pruning changed residual connections (add flag) of: {lost}"

    # ---- Step 9: weight transfer (shape-based, order-independent) -------------------
    current_to_prev = pruned_model.current_to_prev
    org_modules = dict(model.model.named_modules())
    pattern_detect = re.compile(r"model\.\d+\.(one2one_)?cv\d\.\d\.2$")
    transferred = {"conv": [], "bn": []}

    def _o2m(bn_name: str) -> str:
        """Map a one2one_* BN name to its one2many (cv2/cv3) counterpart for mask lookup.

        ``DetectPruned`` builds ``one2one_cv2/cv3`` as a deepcopy of ``cv2/cv3``
        (see head_pruned.py), so both branches are forced to share the same channel
        shapes even though one2one is trained independently and its own BN-gamma mask
        may select a different channel count. The mask used to pick *which* channels
        survive must therefore come from one2many (to match the fixed architecture);
        the actual weight *values* copied are still one2one's own trained values.
        """
        return bn_name.replace(".one2one_cv2.", ".cv2.").replace(".one2one_cv3.", ".cv3.")

    def _build_in_mask(curr_bn, org_in_channels):
        """Build boolean input mask matching org conv's in_channels."""
        prev_bn = current_to_prev.get(curr_bn)
        if prev_bn is None:
            return torch.ones(org_in_channels, dtype=torch.bool)
        if isinstance(prev_bn, list):
            raw = torch.cat([maskbndict[_o2m(n)] for n in prev_bn], dim=0)
        else:
            raw = maskbndict[_o2m(prev_bn)]
        raw = raw.to(torch.bool)
        # If mask is shorter than in_channels, tile (SPPF pooling concat)
        if raw.shape[0] < org_in_channels and org_in_channels % raw.shape[0] == 0:
            raw = raw.repeat(org_in_channels // raw.shape[0])
        # If mask is longer than in_channels, take the LAST in_channels elements
        # (C3k2 split: first half = passthrough, second half = bottleneck input)
        if raw.shape[0] > org_in_channels:
            raw = raw[-org_in_channels:]
        return raw

    def _const_of(bn_name):
        """Activation a pruned channel still emits: with gamma ~ 0 the BN outputs beta, so the channel is act(beta).

        Dropping the channel without accounting for this constant shifts every downstream layer (exp06/07 lost all
        accuracy right after pruning). The constant is folded into the next conv's BN running_mean / bias instead.
        """
        bn = org_modules[bn_name]
        act = getattr(org_modules.get(bn_name.rsplit(".", 1)[0]), "act", nn.Identity())
        with torch.no_grad():
            return act(bn.bias.data.float().clone()) * (1 - maskbndict[bn_name].to(bn.bias.device))

    def _build_in_const(curr_bn, org_in_channels):
        """Per-input-channel constant from pruned channels, laid out exactly like ``_build_in_mask``."""
        prev_bn = current_to_prev.get(curr_bn)
        if prev_bn is None:
            return None
        names = prev_bn if isinstance(prev_bn, list) else [prev_bn]
        raw = torch.cat([_const_of(_o2m(n)) for n in names], dim=0)
        if raw.shape[0] < org_in_channels and org_in_channels % raw.shape[0] == 0:
            raw = raw.repeat(org_in_channels // raw.shape[0])  # max-pool of a constant is the same constant
        if raw.shape[0] > org_in_channels:
            raw = raw[-org_in_channels:]
        return raw

    def _compensation(module_org, curr_bn, out_mask):
        """Contribution of the removed (constant) inputs to each kept output channel (ignores zero-padding borders)."""
        const = _build_in_const(curr_bn, module_org.weight.shape[1])
        if const is None or not const.any():
            return None
        w = module_org.weight.data.float().sum(dim=(2, 3))  # (out, in)
        if out_mask is not None:
            w = w[out_mask]
        return w.to(const.device) @ const

    bn_shift = {}  # pruned BN name -> amount to subtract from running_mean
    for name, module_pruned in pruned_model.named_modules():
        if name.endswith(".dfl"):
            continue
        module_org = org_modules.get(name)
        if module_org is None:
            continue

        # --- Detect head final Conv2d (no BN, special out channels) ---
        if pattern_detect.fullmatch(name) and name in current_to_prev:
            prev_bn = current_to_prev[name]
            in_mask = maskbndict[_o2m(prev_bn)].to(torch.bool)
            module_pruned.weight.data.copy_(module_org.weight.data[:, in_mask, :, :])
            if module_org.bias is not None and module_pruned.bias is not None:
                module_pruned.bias.data.copy_(module_org.bias.data)
                comp = _compensation(module_org, name, None)
                if comp is not None:
                    module_pruned.bias.data += comp.to(module_pruned.bias)
            transferred["conv"].append(name)
            continue

        # --- Conv2d layers (paired with BN) ---
        if isinstance(module_org, nn.Conv2d) and isinstance(module_pruned, nn.Conv2d):
            curr_bn = name[:-4] + "bn"  # .conv → .bn
            if _o2m(curr_bn) not in maskbndict:
                continue
            out_mask = maskbndict[_o2m(curr_bn)].to(torch.bool)

            if module_org.groups > 1:
                # Depthwise: in_ch == out_ch == groups. Use input mask if available.
                if curr_bn in current_to_prev:
                    dw_mask = _build_in_mask(curr_bn, module_org.weight.shape[0])
                    w = module_org.weight.data[dw_mask]
                else:
                    w = module_org.weight.data[out_mask]
            else:
                in_mask = _build_in_mask(curr_bn, module_org.weight.shape[1])
                assert in_mask.shape[0] == module_org.weight.shape[1], (
                    f"{name}: in_mask {in_mask.shape[0]} != weight in_ch {module_org.weight.shape[1]} "
                    f"(curr_bn={curr_bn}, prev={current_to_prev.get(curr_bn)})"
                )
                w = module_org.weight.data[out_mask][:, in_mask]
                comp = _compensation(module_org, curr_bn, out_mask)
                if comp is not None:
                    bn_shift[curr_bn] = comp

            assert w.shape == module_pruned.weight.shape, (
                f"{name}: sliced {w.shape} != pruned {module_pruned.weight.shape}"
            )
            module_pruned.weight.data.copy_(w)
            if module_org.bias is not None and module_pruned.bias is not None:
                module_pruned.bias.data.copy_(module_org.bias.data[out_mask])
            transferred["conv"].append(name)

        # --- BatchNorm2d layers ---
        if isinstance(module_org, nn.BatchNorm2d) and _o2m(name) in maskbndict:
            out_mask = maskbndict[_o2m(name)].to(torch.bool)
            # If pruned size differs from mask (e.g. DWConv BN in ignore set), use input mask
            if out_mask.sum().item() != module_pruned.weight.shape[0] and name in current_to_prev:
                out_mask = _build_in_mask(name, module_org.weight.shape[0])
            module_pruned.weight.data.copy_(module_org.weight.data[out_mask])
            module_pruned.bias.data.copy_(module_org.bias.data[out_mask])
            module_pruned.running_mean.copy_(module_org.running_mean[out_mask])
            module_pruned.running_var.copy_(module_org.running_var[out_mask])
            transferred["bn"].append(name)

    pruned_modules = dict(pruned_model.named_modules())
    for bn_name, shift in bn_shift.items():
        # BN(z + b) == BN'(z) with running_mean' = running_mean - b
        pruned_modules[bn_name].running_mean.sub_(shift.to(pruned_modules[bn_name].running_mean))
    print(f"Folded pruned-channel constants into {len(bn_shift)} BatchNorm layers")
    print(f"Transferred: {len(transferred['conv'])} Conv2d, {len(transferred['bn'])} BatchNorm2d")
    missing_bn = [n for n in maskbndict if n not in transferred["bn"] and n not in ignore_bn_set]
    if missing_bn:
        print(f"WARNING: {len(missing_bn)} BN mask keys not transferred: {missing_bn[:5]}...")

    # ---- Step 10: save -------------------------------------------------------------
    save_path = save_dir / "yolo26_pruned.pt"
    pruned_model.task = "detect"
    torch.save(
        {
            "model": pruned_model,
            "maskbndict": maskbndict,
            "pruned_yaml": pruned_yaml,
            "train_args": {"task": "detect"},
        },
        save_path,
    )
    print(f"Saved {save_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pruned_model = pruned_model.to(device)
    dummy = torch.randn(1, 3, 640, 640, device=device)
    with torch.inference_mode():
        pruned_model(dummy)
    n0 = sum(p.numel() for p in model.model.parameters())
    n1 = sum(p.numel() for p in pruned_model.parameters())
    print(f"Params: {n0 / 1e6:.3f}M -> {n1 / 1e6:.3f}M ({(1 - n1 / n0) * 100:.1f}% reduction)")
    kept_ratio = sum(v.sum().item() for v in maskbndict.values()) / sum(v.numel() for v in maskbndict.values())
    print(f"BN mask kept: {kept_ratio * 100:.1f}% (use --prune-ratio 0.3 for ~30% channel prune)")


if __name__ == "__main__":
    main(parse_opt())
