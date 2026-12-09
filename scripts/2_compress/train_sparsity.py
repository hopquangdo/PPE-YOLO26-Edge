"""Sparsity training of YOLO26: L1 on the BatchNorm gamma so that unimportant channels go to zero before pruning [1].

The penalty is applied to the gradient, not the loss: after backward, ``gamma.grad += sr * sign(gamma)``, with sr
decaying linearly to 10 % over training (engine/trainer.py). Layers whose channels cannot be cut (see
``build_ignore_bn_set``) are left out. Pipeline position: trained model -> sparsity training (this script) -> prune.py.

    python scripts/2_compress/train_sparsity.py --weights weights/yolo26n_sho.pt --data dataset/ppe9/ppe-all.yaml \
        --epochs 200 --patience 200 --batch 8 --imgsz 960 --sr 5e-3 --project runs/... --name n-sparsity

References:
    [1] Z. Liu et al., "Learning Efficient Convolutional Networks through Network Slimming", ICCV 2017.
        arXiv:1708.06519

Example output (runs/ppe9/1_sparsity/A, branch A, 200 epochs, sr 5e-3; last validation in train.log):
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                       all        960      10155      0.693      0.617      0.645      0.364
    -> <project>/<name>/weights/last.pt, the input of prune.py; results.csv holds one row per epoch
"""

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file lives in scripts/<step>/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.prune_utils import build_ignore_bn_set
from ultralytics.utils.torch_utils import unwrap_model


def _bn_gamma_stats(trainer):
    """Log BN gamma stats each epoch."""
    model = unwrap_model(trainer.model)
    ignore = build_ignore_bn_set(model)
    parts = [
        m.weight.detach().abs().flatten()
        for name, m in model.named_modules()
        if isinstance(m, nn.BatchNorm2d) and name not in ignore
    ]
    if not parts:
        return
    g = torch.cat(parts).cpu()
    mean = g.mean().item()
    if not hasattr(trainer, "_bn_gamma_mean0"):
        trainer._bn_gamma_mean0 = mean
    delta_pct = (trainer._bn_gamma_mean0 - mean) / max(trainer._bn_gamma_mean0, 1e-8) * 100.0
    pct_lt_1e1 = (g < 1e-1).float().mean().item() * 100
    pct_lt_1e2 = (g < 1e-2).float().mean().item() * 100
    status = ""
    if mean > 10 or not torch.isfinite(g).all():
        status = " !! UNSTABLE"
    elif delta_pct < -1:
        status = " !! gamma RISING"
    LOGGER.info(
        f"[BN gamma] epoch={trainer.epoch} sr={trainer.sr:.4f} "
        f"mean={mean:.4f} median={g.median():.4f} min={g.min():.2e} "
        f"delta={delta_pct:+.1f}% |<0.1|={pct_lt_1e1:.1f}% |<0.01|={pct_lt_1e2:.1f}%{status}"
    )


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights/pretrained/yolo26n.pt", help="starting checkpoint")
    parser.add_argument("--data", type=str, default="coco128.yaml")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    # sr=1e-2 matches JasonSloan/yolov8-prune's train-sparsity.py (same BN-gamma
    # Network Slimming technique), which reports mAP50=0.964-0.972 after the full
    # sparsity->prune->finetune pipeline — i.e. sparsity training there does NOT
    # crash val to near-zero the way our earlier constant-sr runs did. The other
    # piece of that reference besides sr magnitude: sr decays over training
    # (srtmp = sr*(1-0.9*epoch/epochs), now implemented in engine/trainer.py) so
    # L1 pressure eases off in the back half instead of accumulating the whole run.
    parser.add_argument("--sr", type=float, default=1e-2, help="BN-gamma L1 strength")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="train-sparsity")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exist-ok", action="store_true", help="reuse project/name instead of adding a suffix")
    parser.add_argument("--save-period", type=int, default=-1, help="also keep epochN.pt every N epochs")
    parser.add_argument("--cache", default=None, help="ram | disk | None")
    parser.add_argument("--lr0", type=float, default=None, help="initial SGD lr (None = cfg default 0.01)")
    parser.add_argument("--lrf", type=float, default=None, help="final lr fraction (None = cfg default)")
    return parser.parse_args()


def main(opt):
    last = Path(opt.project) / opt.name / "weights" / "last.pt"
    if opt.exist_ok and last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) != -1:
        model = YOLO(last)  # interrupted run: continue from the last epoch with the saved arguments
        model.add_callback("on_train_epoch_end", _bn_gamma_stats)
        model.train(resume=True)
        return
    model = YOLO(opt.weights)
    model.add_callback("on_train_epoch_end", _bn_gamma_stats)
    model.train(
        sr=opt.sr,
        data=opt.data,
        epochs=opt.epochs,
        patience=opt.patience,
        batch=opt.batch,
        imgsz=opt.imgsz,
        project=opt.project,
        name=opt.name,
        workers=opt.workers,
        device=opt.device,
        seed=opt.seed,
        exist_ok=opt.exist_ok,
        save_period=opt.save_period,
        **({"cache": opt.cache} if opt.cache else {}),
        **({"lr0": opt.lr0} if opt.lr0 is not None else {}),
        **({"lrf": opt.lrf} if opt.lrf is not None else {}),
    )


if __name__ == "__main__":
    main(parse_opt())
