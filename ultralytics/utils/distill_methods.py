"""Phương pháp chưng cất của dự án ("bản B"): CrossKD + PKD + trọng số đồng thuận hai nhánh o2m/o2o (B2).

Dùng qua ``DistillTrainer`` (ultralytics/models/yolo/detect/distill_trainer.py) hoặc ``scripts/2_compress/distill.py``.

    L = L_det + dis · B · [ w_feat · Σ_P PKD(Proj_P(F_s^P), F_t^P)
                            + Σ_br ( Σ w·QFL(ẑ, σ(z_t)) / (Σw·C) + w_reg · Σ w·|d̂ − d_t| / (Σw·4) ) ]

    - Proj_P : Conv1×1 → ReLU → Conv1×1 (c_s → c_t → c_t), mỗi mức P3/P4/P5 một cái, chỉ dùng khi train.
    - PKD    : chuẩn hoá từng kênh của từng ảnh (mean 0, std 1) rồi MSE/2  ≈ 1 − tương quan Pearson.
    - (ẑ, d̂) : đặc trưng student đã chiếu đi qua đầu dự đoán của teacher (đóng băng) — dự đoán chéo.
    - w      : B2, w = (p_m + p_o)/2 · (1 − |p_m − p_o|), p = max_c σ(score teacher) ở nhánh o2m / o2o (không gradient).
    - dis    : 0.14, B: batch size (cùng quy ước với loss phát hiện của Ultralytics).

Projector chỉ dùng khi train — ``strip_distill()`` bỏ nó (và hook) trước khi QAT / export.
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from torch import nn

PROJ_ATTR = "distill_projectors"
DIS = 0.14  # hệ số loss chưng cất mặc định của bản B
DEFAULT_PARAMS = dict(w_feat=1.0, w_reg=4.0, w_o2o=1.0, beta=1.0, agree=True)


# ----------------------------------------------------------------------------- projector
class Projector(nn.Sequential):
    """Conv1×1 → ReLU → Conv1×1 (c_s → c_t → c_t)."""

    def __init__(self, c_s: int, c_t: int):
        super().__init__(nn.Conv2d(c_s, c_t, 1), nn.ReLU(inplace=True), nn.Conv2d(c_t, c_t, 1))


@torch.no_grad()
def build_projectors(student: nn.Module, teacher: nn.Module, layers: list[str], img_size: int = 256) -> nn.ModuleDict:
    """Đọc số kênh thật bằng một forward giả (student đã prune có số kênh lẻ, không hardcode)."""
    from ultralytics.utils.distill_utils import register_feature_hooks, remove_hooks

    dev = next(student.parameters()).device  # student còn ở CPU lúc get_model
    dev_t = next(teacher.parameters()).device  # teacher đã ở GPU (load_checkpoint(device=self.device))
    st, tt = student.training, teacher.training
    student.eval(), teacher.eval()
    hs, fs = register_feature_hooks(student, layers)
    ht, ft = register_feature_hooks(teacher, layers)
    try:
        student(torch.zeros(1, 3, img_size, img_size, device=dev))
        teacher(torch.zeros(1, 3, img_size, img_size, device=dev_t))
    finally:
        remove_hooks(hs), remove_hooks(ht)
        student.train(st), teacher.train(tt)
    return nn.ModuleDict({n.replace(".", "_"): Projector(fs[n].shape[1], ft[n].shape[1]) for n in layers}).to(dev)


def parse_params(raw) -> dict:
    """``kd_params`` nhận dict hoặc chuỗi JSON (vd ``'{"agree": false}'`` từ CLI); thiếu key nào lấy mặc định."""
    if not raw:
        raw = {}
    p = raw if isinstance(raw, dict) else json.loads(raw)
    unknown = set(p) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"kd_params không hợp lệ: {sorted(unknown)}. Hợp lệ: {sorted(DEFAULT_PARAMS)}")
    return {**DEFAULT_PARAMS, **p}


# ----------------------------------------------------------------------------- thành phần loss
def _branch(preds, name):
    return preds[name] if isinstance(preds, dict) and name in preds else preds


def _pkd(s, t):
    """PKD: chuẩn hoá từng kênh (theo từng ảnh) rồi MSE/2 ≈ 1 − r (Pearson)."""
    n, c = s.shape[:2]
    s, t = s.reshape(n, c, -1), t.reshape(n, c, -1)
    s = (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + 1e-6)
    t = (t - t.mean(-1, keepdim=True)) / (t.std(-1, keepdim=True) + 1e-6)
    return F.mse_loss(s, t) / 2


def _qfl_kd(logits, target, beta=1.0):
    """Quality Focal Loss với nhãn mềm của teacher."""
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (
        (logits.sigmoid() - target).abs().pow(beta)
    )


def agreement_weight(t_m: dict, t_o: dict, agree: bool = True) -> torch.Tensor:
    """B2: w = (p_m + p_o)/2 · (1 − |p_m − p_o|), shape (B, 1, A), không gradient."""
    p_m = t_m["scores"].detach().sigmoid().amax(1, keepdim=True)
    p_o = t_o["scores"].detach().sigmoid().amax(1, keepdim=True)
    w = (p_m + p_o) / 2
    return w * (1.0 - (p_m - p_o).abs()) if agree else w


def ckd_b_loss(model, teacher_preds, P: dict | None = None) -> torch.Tensor:
    """Loss chưng cất bản B (chưa nhân ``dis`` và batch size).

    ``model``: student đã gắn teacher (``DistillMixin``), có ``_student_feats``/``_teacher_feats`` của 3 tầng neck.
    ``P`` (kd_params): w_feat=1, w_reg=4, w_o2o=1, beta=1 (QFL), agree=True (bật B2).
    """
    P = parse_params(P)
    w_feat, w_reg, w_o2o, beta = float(P["w_feat"]), float(P["w_reg"]), float(P["w_o2o"]), float(P["beta"])
    proj = getattr(model, PROJ_ATTR)
    layers = model._feat_layers

    projected = [proj[n.replace(".", "_")](model._student_feats[n]) for n in layers]
    total = sum(_pkd(s, model._teacher_feats[n]) for s, n in zip(projected, layers)) * w_feat

    t_m, t_o = _branch(teacher_preds, "one2many"), _branch(teacher_preds, "one2one")
    if t_m["boxes"].shape[1] != 4:
        raise ValueError("Bản B cần head reg_max = 1 (YOLO26); head có DFL không dùng được L1 trên 4 khoảng cách.")
    w = agreement_weight(t_m, t_o, bool(P["agree"]))

    head = model._teacher.model[-1]
    for br, t_out, wb in (("one2many", t_m, 1.0), ("one2one", t_o, w_o2o)):
        if wb == 0 or (br == "one2one" and getattr(head, "one2one_cv2", None) is None):
            continue  # teacher không có nhánh o2o (không end2end) thì chỉ dùng o2m
        d = getattr(head, br)
        ob, oc = [], []
        for i, x in enumerate(projected):  # đặc trưng student (đã chiếu) → head của TEACHER
            fb = fc = x
            for k in range(3):
                fb, fc = d["box_head"][i][k](fb), d["cls_head"][i][k](fc)
            ob.append(fb.flatten(2)), oc.append(fc.flatten(2))
        re_box, re_cls = torch.cat(ob, -1), torch.cat(oc, -1)
        lc = (_qfl_kd(re_cls, t_out["scores"].detach().sigmoid(), beta) * w).sum() / (w.sum() * re_cls.shape[1] + 1e-9)
        l1 = (re_box - t_out["boxes"].detach()).abs()
        lr = (l1 * w).sum() / (w.sum() * l1.shape[1] + 1e-9)
        total = total + wb * (lc + w_reg * lr)
    return total


# ----------------------------------------------------------------------------- sau khi train
_TRAIN_ONLY_ATTRS = ("_feat_layers", "_dis", "_kd_params", "_kd_calls")


def strip_distill(src: str, dst: str, pruned_ckpt: str | None = None) -> None:
    """Chuẩn hoá checkpoint sau chưng cất để đánh giá / QAT / export.

    1. Bỏ projector (module chỉ dùng khi train) và các thuộc tính chưng cất.
    2. Gỡ forward hook còn sót (hook giữ feature map P3/P4/P5 làm file phình to).
    3. Trả class về DetectionModelPruned / DetectionModel.
    4. Gắn lại ``maskbndict`` từ checkpoint prune — trainer KHÔNG lưu key này, mà QAT (finetune=True) bắt buộc phải có.
    """
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.tasks_pruned import DetectionModelPruned

    ck = torch.load(src, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ck.get(key)
        if m is None:
            continue
        m._modules.pop(PROJ_ATTR, None)
        for attr in _TRAIN_ONLY_ATTRS:
            m.__dict__.pop(attr, None)
        for mod in m.modules():
            mod._forward_hooks.clear()
            mod._forward_pre_hooks.clear()
        m.__class__ = DetectionModelPruned if isinstance(m, DetectionModelPruned) else DetectionModel
    if pruned_ckpt and "maskbndict" not in ck:
        ck["maskbndict"] = torch.load(pruned_ckpt, map_location="cpu", weights_only=False)["maskbndict"]
    torch.save(ck, dst)
