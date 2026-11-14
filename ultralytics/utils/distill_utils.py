"""Tiện ích cho chưng cất: forward hook lấy đặc trưng các tầng neck của student và teacher."""

from __future__ import annotations

import torch
from torch import nn


class _FeatureHook:
    """Hook forward dạng class để pickle được (closure nội bộ không pickle được, trong khi model gắn hook này có thể bị
    deepcopy khi lưu EMA/checkpoint).
    """

    def __init__(self, feats: dict[str, torch.Tensor], name: str):
        self.feats = feats
        self.name = name

    def __call__(self, _module, _inputs, output):
        self.feats[self.name] = output


def register_feature_hooks(model: nn.Module, layer_names: list[str]) -> tuple[list, dict[str, torch.Tensor]]:
    """Đăng ký forward hook lưu output của ``layer_names`` vào một dict dùng chung.

    Trả về danh sách handle (gọi ``.remove()`` từng cái khi xong) và dict sẽ được ghi đè bằng activation mới nhất sau
    mỗi lần forward.
    """
    feats: dict[str, torch.Tensor] = {}
    named = dict(model.named_modules())
    handles = []
    for name in layer_names:
        if name not in named:
            raise KeyError(f"layer '{name}' not found in model (available e.g. {list(named)[:5]}...)")
        handles.append(named[name].register_forward_hook(_FeatureHook(feats, name)))
    return handles, feats


def remove_hooks(handles: list) -> None:
    """Gỡ các forward hook đã đăng ký trước đó."""
    for h in handles:
        h.remove()
