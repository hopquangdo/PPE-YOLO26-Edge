"""Chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh): teacher YOLO26s-SHO -> student YOLO26n.

Student có thể là:
  - checkpoint YOLO26n thường (vd ``yolo26n.pt``)             -> chưng cất bình thường;
  - checkpoint đã prune (có ``maskbndict``, đầu ra của prune.py) -> phục hồi độ chính xác sau prune.
Script tự nhận ra hai trường hợp. Siêu tham số huấn luyện mặc định là bộ SHO của YOLO26n (``SHO_HP`` dưới đây),
đúng cấu hình đã dùng cho kết quả của đồ án. Xong sẽ ghi thêm ``weights/best_clean.pt`` (đã bỏ projector, có
``maskbndict`` nếu student là model prune) để đánh giá / QAT / export.

Ví dụ:
    python scripts/2_compress/distill.py --teacher yolo26s_sho_best.pt --student yolo26n.pt
    python scripts/2_compress/distill.py --teacher yolo26s_sho_best.pt --student <prune>/p50/yolo26_pruned.pt --seed 1

Ví dụ đầu ra (runs/ppe9/3_recover/B/kd/seed_0/train.log, nhánh B, student đã prune 50 %):
    [distill] student=.../prune/B5/yolo26_pruned.pt (đã prune), teacher=.../sho-s/train/sho/weights/best.pt, dis=0.14, seed=0
    Distillation (bản B) enabled: ..., dis=0.14, kd_params={'w_feat': 1.0, 'w_reg': 4.0, 'w_o2o': 1.0, 'beta': 1.0, 'agree': True}
    100 epochs completed in 7.521 hours.
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                       all        960      10155      0.694      0.633      0.658      0.378
    [distill] xong: .../kd/B_kd/weights/best_clean.pt  (đã bỏ projector; dùng file này để đánh giá / QAT / export)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file lives in scripts/<step>/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.models.yolo.detect.distill_trainer import DistillTrainer
from ultralytics.utils.distill_methods import DIS, strip_distill

# Bộ siêu tham số SHO của YOLO26n (đọc từ yolo26n_sho_best.pt) — dùng cho mọi lần chưng cất của đồ án.
SHO_HP = dict(
    optimizer="AdamW",
    lr0=0.00157381926928287,
    lrf=0.14124556493225743,
    momentum=0.8463576924993821,
    weight_decay=7.624175411556343e-05,
    warmup_epochs=4.019381514606733,
    warmup_momentum=0.5521914198865376,
    warmup_bias_lr=0.1,
    box=7.5,
    cls=0.5,
    dfl=1.5,  # với YOLO26 (reg_max=1) đây là trọng số loss L1 trên 4 khoảng cách hộp
    cos_lr=False,
    close_mosaic=10,
    nbs=64,
    patience=30,
    amp=True,
    deterministic=True,
)
# Tham số huấn luyện được phép lấy từ checkpoint khác qua --hp-from
HP_KEYS = [
    "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
    "box", "cls", "dfl", "cos_lr", "close_mosaic", "nbs", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
    "shear", "perspective", "flipud", "fliplr", "mosaic", "mixup", "cutmix", "copy_paste", "erasing", "patience",
]


def parse_opt():
    p = argparse.ArgumentParser(description="Chưng cất bản B cho YOLO26")
    p.add_argument("--teacher", required=True, help="checkpoint teacher (YOLO26s-SHO)")
    p.add_argument("--student", "--student-checkpoint", dest="student", required=True,
                   help="checkpoint student: yolo26n.pt hoặc checkpoint đã prune (có maskbndict)")
    p.add_argument("--data", default="dataset/ppe9/ppe-all.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dis", type=float, default=DIS, help="hệ số loss chưng cất (mặc định 0.14)")
    p.add_argument("--kd-params", default=None, help='chỉ cho ablation, JSON vd \'{"agree": false}\'')
    p.add_argument("--hp-from", default=None, help="lấy siêu tham số huấn luyện từ train_args của checkpoint này "
                                                    "thay cho bộ SHO mặc định")
    p.add_argument("--warmup-bias-lr", type=float, default=None,
                   help="ghi đè warmup_bias_lr (0 khi phục hồi mô hình vừa cắt: 0.1 + AdamW làm mAP sụt ở epoch 1)")
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/distill")
    p.add_argument("--name", default=None, help="mặc định: kd-<tên student>-s<seed>")
    p.add_argument("--fraction", type=float, default=1.0, help="tỉ lệ tập train (chạy thử nhanh)")
    p.add_argument("--exist-ok", action="store_true")
    return p.parse_args()


def training_hp(hp_from: str | None) -> dict:
    if not hp_from:
        return dict(SHO_HP)
    ta = torch.load(hp_from, map_location="cpu", weights_only=False).get("train_args") or {}
    hp = {k: ta[k] for k in HP_KEYS if k in ta and k in DEFAULT_CFG_DICT}
    if not hp:
        raise ValueError(f"{hp_from} không có train_args")
    return hp


def main(opt):
    ck = torch.load(opt.student, map_location="cpu", weights_only=False)
    pruned = isinstance(ck, dict) and "maskbndict" in ck
    del ck
    name = opt.name or f"kd-{Path(opt.student).stem}-s{opt.seed}"
    print(f"[distill] student={opt.student} ({'đã prune' if pruned else 'không prune'}), teacher={opt.teacher}, "
          f"dis={opt.dis}, seed={opt.seed}")

    model = YOLO(opt.student)
    model.train(
        trainer=DistillTrainer,
        teacher=opt.teacher,
        dis=opt.dis,
        kd_params=opt.kd_params,
        finetune=pruned,  # True -> trainer dựng lại kiến trúc prune từ maskbndict
        data=opt.data,
        epochs=opt.epochs,
        batch=opt.batch,
        imgsz=opt.imgsz,
        seed=opt.seed,
        device=opt.device,
        workers=opt.workers,
        project=str(Path(opt.project).resolve()),  # tuyệt đối, để không bị lồng vào runs/detect/
        name=name,
        fraction=opt.fraction,
        exist_ok=opt.exist_ok,
        **{**training_hp(opt.hp_from),
           **({"warmup_bias_lr": opt.warmup_bias_lr} if opt.warmup_bias_lr is not None else {})},
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        clean = best.with_name("best_clean.pt")
        strip_distill(str(best), str(clean), pruned_ckpt=opt.student if pruned else None)
        print(f"[distill] xong: {clean}  (đã bỏ projector; dùng file này để đánh giá / QAT / export)")


if __name__ == "__main__":
    main(parse_opt())
