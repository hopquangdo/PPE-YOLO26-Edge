"""Distillation trainer: teacher YOLO26 (đóng băng) -> student YOLO26 (đã prune hoặc không), phương pháp bản B.

Bản B = CrossKD + PKD + trọng số đồng thuận hai nhánh o2m/o2o, xem ``ultralytics/utils/distill_methods.py`` và
``docs/method/3_distillation.md``.

Ràng buộc tích hợp:
  - Teacher không bao giờ là submodule đã đăng ký của student, để ``build_optimizer`` (duyệt
    ``self.model.named_modules()``) không bao giờ thấy tham số của teacher.
  - Không đụng vào nhánh ``sr`` (sparsity training) của ``BaseTrainer`` — chưng cất chạy với ``sr=0``.
  - Tái dùng ``DetectionTrainer.get_model()`` qua ``super()`` để giữ logic nạp model prune (``maskbndict``).
"""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.nn.tasks_pruned import DetectionModelPruned
from ultralytics.utils import DEFAULT_CFG, LOGGER, colorstr
from ultralytics.utils.distill_methods import DIS, PROJ_ATTR, build_projectors, ckd_b_loss, parse_params
from ultralytics.utils.distill_utils import register_feature_hooks, remove_hooks

FEAT_LAYERS = ["model.16", "model.19", "model.22"]  # đầu ra neck P3/P4/P5 của YOLO26


def _teacher_forward_preds(teacher: nn.Module, img: torch.Tensor) -> dict:
    """Forward teacher với BN/dropout ở eval mode nhưng head vẫn trả về preds thô của cả hai nhánh.

    Chỉ cần cờ ``training`` của head là True để ``forward`` bỏ qua bước hậu xử lý.
    """
    head = teacher.model[-1]
    was_head_training = head.training
    head.training = True
    try:
        with torch.no_grad():
            preds = teacher(img)
    finally:
        head.training = was_head_training
    return preds


class DistillMixin:
    """Thêm loss chưng cất bản B lên trên ``*.loss()`` bình thường.

    Được mix vào ``DetectionModel``/``DetectionModelPruned`` bằng cách đổi class trong ``DistillTrainer.get_model()``,
    nên dùng được cho cả student đã prune lẫn student là một scale nhỏ hơn bình thường.
    """

    _DISTILL_ONLY_ATTRS = ("_teacher", "_student_hooks", "_teacher_hooks", "_student_feats", "_teacher_feats")

    def attach_teacher(
        self,
        teacher: nn.Module,
        feat_layers: list[str] | None = None,
        dis: float | None = None,
        kd_params: dict | None = None,
    ) -> None:
        feat_layers = feat_layers or FEAT_LAYERS
        object.__setattr__(self, "_teacher", teacher)  # ẩn khỏi named_modules()/parameters()
        self._dis = float(dis) if dis is not None else DIS
        self._kd_params = parse_params(kd_params)
        setattr(self, PROJ_ATTR, build_projectors(self, teacher, feat_layers))  # submodule thật, có thể train
        self._feat_layers = feat_layers
        self._student_hooks, self._student_feats = register_feature_hooks(self, feat_layers)
        self._teacher_hooks, self._teacher_feats = register_feature_hooks(teacher, feat_layers)

    def detach_teacher(self) -> None:
        """Gỡ hook và bỏ tham chiếu teacher (vd trước khi export)."""
        if hasattr(self, "_student_hooks"):
            remove_hooks(self._student_hooks)
        if hasattr(self, "_teacher_hooks"):
            remove_hooks(self._teacher_hooks)
        for attr in self._DISTILL_ONLY_ATTRS:
            if hasattr(self, attr):
                object.__delattr__(self, attr) if attr == "_teacher" else delattr(self, attr)

    def __deepcopy__(self, memo):
        """Loại bỏ teacher + hook khi bị deepcopy (lúc khởi tạo EMA, lúc lưu checkpoint)."""
        import copy as _copy

        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k in self._DISTILL_ONLY_ATTRS:
                continue
            setattr(new, k, _copy.deepcopy(v, memo))
        return new

    def loss(self, batch: dict, preds=None):
        # Validation giữa lúc train chạy trên bản EMA (deep-copy), hook của nó vẫn trỏ về dict của model gốc nên
        # dict riêng của bản copy luôn rỗng -> trả về loss phát hiện thuần thay vì crash.
        if getattr(self, "_teacher", None) is None or any(
            n not in getattr(self, "_student_feats", {}) for n in getattr(self, "_feat_layers", ())
        ):
            return super().loss(batch, preds)

        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])  # kích hoạt hook, điền self._student_feats
        task_loss, loss_items = self.criterion(preds, batch)

        teacher_preds = _teacher_forward_preds(self._teacher, batch["img"])  # điền self._teacher_feats
        raw = ckd_b_loss(self, teacher_preds, self._kd_params)
        # quy ước loss của Ultralytics: dis * L * batch_size, cộng MỘT lần vào tổng loss
        dis_term = (raw * self._dis * batch["img"].shape[0]).reshape(1)

        self._kd_calls = getattr(self, "_kd_calls", 0) + 1
        if self._kd_calls == 1:
            LOGGER.info(f"[distill] bản B đang chạy: L_KD={float(raw.detach()):.4f}, dis={self._dis}")
        return torch.cat([task_loss.reshape(-1), dis_term]), loss_items


class DistillDetectionModelPruned(DistillMixin, DetectionModelPruned):
    """Student YOLO26 đã prune, có loss chưng cất."""


class DistillDetectionModel(DistillMixin, DetectionModel):
    """Student YOLO26 không prune (scale bất kỳ), có loss chưng cất."""


class DistillTrainer(DetectionTrainer):
    """DetectionTrainer + chưng cất bản B từ một teacher đóng băng.

    Kwarg thêm cho ``model.train(...)`` (bị pop ở đây, trước khi ``get_cfg`` kiểm tra key lạ):
        teacher (str): đường dẫn checkpoint teacher (bắt buộc).
        dis (float): hệ số loss chưng cất, mặc định 0.14.
        kd_params (dict | str JSON): tham số phụ (w_feat, w_reg, w_o2o, beta, agree) — chỉ dùng cho ablation.
    """

    _REMOVED = ("lambda_cwd", "kd_temperature", "kd_alpha_max_epoch")

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks=None):
        overrides = dict(overrides or {})
        self.teacher_weights = overrides.pop("teacher", None)
        method = overrides.pop("kd_method", "ckd_b")
        if method != "ckd_b":
            raise ValueError(f"kd_method='{method}' đã bị bỏ; DistillTrainer chỉ còn phương pháp bản B ('ckd_b').")
        old = [k for k in self._REMOVED if k in overrides]
        if old:
            raise ValueError(f"Tham số {old} thuộc phương pháp CWD cũ, đã bị bỏ. Bản B chỉ nhận teacher, dis, kd_params.")
        dis = overrides.pop("dis", None)
        self.dis = float(dis) if dis is not None else DIS
        self.kd_params = parse_params(overrides.pop("kd_params", None))
        if not self.teacher_weights:
            raise ValueError("DistillTrainer cần checkpoint teacher: model.train(..., teacher='yolo26s.pt').")
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True, maskbndict=None):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose, maskbndict=maskbndict)
        teacher, _ = load_checkpoint(self.teacher_weights, device=self.device)
        for p in teacher.parameters():
            p.requires_grad = False

        model.__class__ = DistillDetectionModelPruned if isinstance(model, DetectionModelPruned) else DistillDetectionModel
        model.attach_teacher(teacher, dis=self.dis, kd_params=self.kd_params)
        LOGGER.info(
            colorstr("yellow", f"Distillation (bản B) enabled: teacher={self.teacher_weights}, dis={self.dis}, "
                     f"kd_params={self.kd_params}")
        )
        return model
