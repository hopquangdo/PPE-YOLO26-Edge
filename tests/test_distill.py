"""Kiểm thử đơn vị cho chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh).

Chạy trên CPU, không cần data hay checkpoint: student YOLO26n / teacher YOLO26s dựng từ yaml (9 lớp).
    pytest tests/test_distill.py -q
"""

import pytest
import torch

from ultralytics.models.yolo.detect.distill_trainer import (
    DistillDetectionModel,
    DistillTrainer,
    _teacher_forward_preds,
)
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.distill_methods import DEFAULT_PARAMS, PROJ_ATTR, ckd_b_loss, parse_params, strip_distill

IMG = 64


def _pair():
    torch.manual_seed(0)
    student = DetectionModel("yolo26n.yaml", nc=9, verbose=False)
    teacher = DetectionModel("yolo26s.yaml", nc=9, verbose=False).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    student.__class__ = DistillDetectionModel
    student.attach_teacher(teacher, dis=0.14)
    student.train()
    return student, teacher


def _kd_forward(student, teacher, img):
    student.forward(img)  # hook ghi đặc trưng student
    return _teacher_forward_preds(teacher, img)  # hook ghi đặc trưng teacher


def test_projector_shapes():
    student, _ = _pair()
    proj = getattr(student, PROJ_ATTR)
    # YOLO26n -> YOLO26s: P3 64->128, P4 128->256, P5 256->512
    assert [p[0].in_channels for p in proj.values()] == [64, 128, 256]
    assert [p[-1].out_channels for p in proj.values()] == [128, 256, 512]
    assert sum(x.numel() for x in proj.parameters()) == 517888


def test_ckd_b_gradient_flow():
    """L_KD chỉ cập nhật projector + backbone/neck student; không chạm head student, không chạm teacher."""
    student, teacher = _pair()
    img = torch.rand(2, 3, IMG, IMG)
    tp = _kd_forward(student, teacher, img)
    loss = ckd_b_loss(student, tp, {})
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters()), "teacher không được nhận gradient"
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(student, PROJ_ATTR).parameters())
    head = student.model[-1]
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in head.parameters()), (
        "head student chỉ học từ nhãn thật"
    )
    assert student.model[0].conv.weight.grad.abs().sum() > 0, "gradient KD phải tới backbone"


def test_b2_toggle():
    """kd_params agree=False tắt B2 (chỉ còn trọng số độ tin cậy) → loss cross-head khác khi bật B2."""
    student, teacher = _pair()
    # teacher mới khởi tạo có o2o = deepcopy(o2m) nên hai nhánh trùng nhau → B2 = 1; làm lệch nhánh o2o
    with torch.no_grad():
        for m in teacher.model[-1].one2one_cv3:
            m[-1].bias.add_(torch.randn_like(m[-1].bias))
    img = torch.rand(2, 3, IMG, IMG)
    tp = _kd_forward(student, teacher, img)
    with torch.no_grad():
        a = ckd_b_loss(student, tp, {"w_feat": 0.0})
        b = ckd_b_loss(student, tp, {"w_feat": 0.0, "agree": False})
    assert torch.isfinite(a) and torch.isfinite(b) and not torch.allclose(a, b)


def test_parse_params():
    assert parse_params(None) == DEFAULT_PARAMS
    assert parse_params('{"agree": false}') == {**DEFAULT_PARAMS, "agree": False}
    with pytest.raises(ValueError):
        parse_params({"lambda_cwd": 2})


def test_strip_distill_roundtrip(tmp_path):
    student, _ = _pair()
    src, dst = tmp_path / "best.pt", tmp_path / "best_clean.pt"
    import copy

    torch.save({"model": copy.deepcopy(student), "ema": None, "train_args": {}}, src)
    strip_distill(str(src), str(dst))
    m = torch.load(dst, map_location="cpu", weights_only=False)["model"]
    assert type(m) is DetectionModel
    assert PROJ_ATTR not in m._modules
    assert not any(hasattr(m, a) for a in ("_dis", "_kd_params", "_feat_layers"))
    assert not any(mod._forward_hooks for mod in m.modules()), "hook lấy đặc trưng phải bị gỡ"
    m.eval()(torch.rand(1, 3, IMG, IMG))  # chạy được như model thường


@pytest.mark.parametrize("kw", [{"kd_method": "cwd_kd"}, {"kd_method": "builtin"}, {"lambda_cwd": 2.0}])
def test_old_methods_rejected(kw):
    """Các phương pháp cũ (CWD, builtin) đã bị bỏ: trainer báo lỗi rõ ràng thay vì chạy sai."""
    with pytest.raises(ValueError):
        DistillTrainer(overrides={"teacher": "yolo26s.pt", "model": "yolo26n.yaml", **kw})
