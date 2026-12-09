"""Check a pruned checkpoint against its unpruned source: output fidelity and real cost.

Three models are compared on the same images (raw one2one head scores, before top-k):
  source            the sparsity-trained checkpoint
  source, gamma=0   the source with the BN gamma of every pruned channel set to 0 (beta kept) -- what pruning *should*
                    compute; its gap to the source is the inherent cost of the chosen ratio
  pruned            the checkpoint written by prune.py; its gap to "gamma=0" is the transfer error (should be ~0)
Params / GFLOPs are measured after fuse() on both, i.e. as deployed (BN folded, one2many head removed).

Usage:
    python scripts/2_compress/check_prune.py --source runs/.../sparsity/weights/last.pt --pruned runs/.../prune/yolo26_pruned.pt \
        --images dataset/baseline_dhh/valid/images --out runs/.../prune/check.json

Output format (printed and written to --out as JSON):
    {"channels_kept": <share of BN channels kept>, "params_M": [source, pruned], "GFLOPs": [source, pruned],
     "params_reduction": ..., "gflops_reduction": ...,
     "score_gap_ratio_cost": <source vs gamma=0>, "score_gap_transfer_error": <gamma=0 vs pruned, ~0>,
     "score_gap_total": <source vs pruned>, "confident_anchors": <anchors with source score > 0.25>}
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.nn.tasks_pruned import DetectionModelPruned  # noqa: F401  (unpickling pruned checkpoints)
from ultralytics.utils.torch_utils import get_flops


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return (ck.get("ema") or ck["model"]).float().eval(), ck.get("maskbndict")


def scores(model, x):
    with torch.no_grad():
        _, preds = model(x)
    return preds["one2one"]["scores"].sigmoid().amax(1)  # best class score per anchor


def cost(model, imgsz):
    m = copy.deepcopy(model).fuse(verbose=False)
    return sum(p.numel() for p in m.parameters()) / 1e6, get_flops(m, imgsz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--pruned", required=True)
    ap.add_argument("--images", default="dataset/ppe9/BASELINE/v1/valid/images")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out")
    args = ap.parse_args()

    src, _ = load(args.source)
    pruned, masks = load(args.pruned)
    zeroed = copy.deepcopy(src)
    for name, m in zeroed.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d) and name in masks:
            m.weight.data.mul_(masks[name])

    files = sorted(Path(args.images).iterdir())[: args.n]
    x = np.stack([np.asarray(Image.open(f).convert("RGB").resize((args.imgsz, args.imgsz))) for f in files])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    s0, sz, sp = scores(src, x), scores(zeroed, x), scores(pruned, x)
    conf = s0 > 0.25  # anchors the source is confident about
    gap = lambda a, b: (a - b).abs()[conf].mean().item()
    (p0, f0), (p1, f1) = cost(src, args.imgsz), cost(pruned, args.imgsz)
    kept = sum(v.sum().item() for v in masks.values()) / sum(v.numel() for v in masks.values())
    res = {
        "channels_kept": kept, "params_M": [p0, p1], "GFLOPs": [f0, f1],
        "params_reduction": 1 - p1 / p0, "gflops_reduction": 1 - f1 / f0,
        "score_gap_ratio_cost": gap(sz, s0), "score_gap_transfer_error": gap(sp, sz), "score_gap_total": gap(sp, s0),
        "confident_anchors": int(conf.sum()),
    }  # fmt: skip
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
