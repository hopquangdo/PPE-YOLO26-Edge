"""Recovery training of a pruned YOLO26 by plain supervised fine-tuning (no teacher).

Alternative to distill.py after prune.py; the checkpoint's ``maskbndict`` rebuilds the pruned architecture.

    python scripts/2_compress/finetune.py --weights runs/.../prune/p50/yolo26_pruned.pt \
        --data dataset/ppe9/ppe-all.yaml --epochs 100 --batch 8 --imgsz 960 --project runs/... --name n-finetune-p50

Example output (runs/ppe9/3_recover/A/ft/seed_0/train.log, branch A pruned at 50 %, same settings run through
run/run_distill.py --dis 0):
    100 epochs completed in 8.006 hours.
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                       all        960      10155      0.704      0.622      0.655      0.373
    -> <project>/<name>/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file lives in scripts/<step>/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", type=str, default="weights/yolo26_pruned.pt", help="pruned checkpoint from prune.py"
    )
    parser.add_argument("--data", type=str, default="coco128.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    # the other SHO hyperparameters; None keeps the Ultralytics default
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--warmup-momentum", type=float, default=None)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="finetune-yolo26-pruned")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exist-ok", action="store_true", help="reuse project/name instead of adding a suffix")
    return parser.parse_args()


def main(opt):
    model = YOLO(opt.weights)
    model.train(
        data=opt.data,
        epochs=opt.epochs,
        finetune=True,
        optimizer="AdamW",
        warmup_bias_lr=0.0,  # default 0.1 = 100x lr0 on biases during warmup, which wrecks an already trained head
        lr0=opt.lr0,
        momentum=opt.momentum,
        patience=opt.patience,
        batch=opt.batch,
        imgsz=opt.imgsz,
        project=opt.project,
        name=opt.name,
        workers=opt.workers,
        device=opt.device,
        seed=opt.seed,
        exist_ok=opt.exist_ok,
        **{k: v for k, v in dict(lrf=opt.lrf, weight_decay=opt.weight_decay, warmup_epochs=opt.warmup_epochs,
                                 warmup_momentum=opt.warmup_momentum).items() if v is not None},
    )


if __name__ == "__main__":
    main(parse_opt())
