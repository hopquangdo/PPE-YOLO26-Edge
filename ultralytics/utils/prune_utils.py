"""Pruning utilities for YOLO26 architecture."""

from __future__ import annotations

import re

from torch import nn

from ultralytics.nn.modules import Conv, DWConv
from ultralytics.nn.modules.block import (
    C2PSA,
    SPPF,
    Bottleneck,
    PSABlock,
)


def _bn_name(parent: str, leaf: str) -> str:
    return f"{parent}.{leaf}" if parent else leaf


def build_ignore_bn_set(model: nn.Module) -> set[str]:
    """Return BN layer names excluded from sparsity training and channel pruning.

    Lý do bỏ qua: các lớp này có kênh đầu ra bị một ràng buộc cấu trúc khóa lại nên không thể cắt theo |γ| riêng.
    Lớp nằm trên phép cộng của kết nối tắt phải giữ cùng số kênh ở hai vế, gồm cv1 sinh ra x và cv2 của Bottleneck
    sinh ra f(x) trong x + f(x), cùng cv2 của SPPF được cộng ngược vào đầu vào. Trong PSABlock và C2PSA, q, k, v
    chia theo số kênh của mỗi head, proj và ffn.1 cộng vào dòng residual, còn cv1 và cv2 của C2PSA tách rồi ghép
    nhánh attention với nhánh bỏ qua. Ở tích chập depthwise, kênh ra thứ i chỉ phụ thuộc kênh vào thứ i nên số kênh
    do lớp trước quyết định. cv3 của C3k sinh ra cả nhánh C3k đi vào phép nối của khối C3k2 nên được giữ nguyên.
    Các lớp này không bị cắt kênh ra, nhưng kênh vào vẫn giảm theo khi lớp phía trước bị cắt. Lớp không nằm trong
    tập này vẫn có thể giữ đủ kênh nếu mọi |γ| vượt ngưỡng hoặc số kênh làm tròn lên bội K bằng số kênh gốc.
    """
    ignore: set[str] = set()

    for name, m in model.named_modules():
        # 1. Bottleneck có shortcut: y = x + cv2(cv1(x)), hai vế phép cộng phải cùng số kênh.
        #    Ví dụ khối 6: Bottleneck "model.6.m.0.m.0" có x do "model.6.m.0.cv1" sinh ra (32 kênh).
        #    Nếu cắt riêng m.0.cv1 còn 30 kênh trong khi cv2 vẫn ra 32 kênh thì phép cộng 30 + 32 bị lệch.
        #    cv1 của Bottleneck không bị khóa vì đầu ra chỉ đi vào cv2, ví dụ được cắt 32 -> 31.
        if isinstance(m, Bottleneck) and m.add:
            parent = name.rsplit(".", 2)[0]  # "model.6.m.0.m.0" -> "model.6.m.0" (khối cha C3k)
            ignore.add(_bn_name(parent, "cv1.bn"))  # khóa m.0.cv1: lớp sinh ra x
            ignore.add(_bn_name(name, "cv2.bn"))  # khóa Bottleneck.cv2: lớp sinh ra f(x) cộng vào x
            # Bottleneck thứ hai "model.6.m.0.m.1" khóa thêm "model.6.m.0.m.1.cv2.bn"; m.0.cv1 đã khóa rồi.
            # Kênh vào của lớp bị khóa vẫn giảm theo lớp trước, ví dụ m.0.cv1 có input 64 -> 38.

        # 2. SPPF có shortcut: y = x + cv2(...), đầu ra cv2 cộng ngược vào đầu vào nên phải giữ đủ kênh.
        #    Ví dụ SPPF "model.9": đầu vào 256 kênh thì "model.9.cv2" cũng phải ra đúng 256 kênh.
        if isinstance(m, SPPF) and getattr(m, "add", False):
            ignore.add(_bn_name(name, "cv2.bn"))  # khóa cv2 của SPPF

        # 3. Khối attention PSABlock:
        #    qkv chia kênh theo từng head, cắt một kênh sẽ làm lệch kích thước head;
        #    proj và ffn.1 cộng ngược vào dòng residual nên phải cùng số kênh với đầu vào;
        #    pe là conv depthwise chạy trên v nên số kênh phải bằng v.
        #    Ví dụ 2 head x 64 kênh: qkv phải giữ đủ 2 x 64, proj ra 128 để cộng với x 128 kênh.
        if isinstance(m, PSABlock):
            ignore.add(_bn_name(name, "attn.qkv.bn"))  # khóa q, k, v
            ignore.add(_bn_name(name, "attn.proj.bn"))  # khóa proj: cộng vào residual
            ignore.add(_bn_name(name, "attn.pe.bn"))  # khóa pe: depthwise trên v
            ignore.add(_bn_name(name, "ffn.1.bn"))  # khóa lớp cuối FFN: cộng vào residual

        # 4. C2PSA: cv1 ra rồi tách đôi thành nhánh attention và nhánh đi thẳng, cv2 ghép hai nhánh lại.
        #    Ví dụ cv1 ra 256 = 128 | 128; nếu cắt cv1 còn 250 thì không chia đều được cho PSABlock.
        if isinstance(m, C2PSA):
            ignore.add(_bn_name(name, "cv1.bn"))  # khóa cv1: điểm tách đôi
            ignore.add(_bn_name(name, "cv2.bn"))  # khóa cv2: đầu ra của khối

        # 5. Conv depthwise (groups == in_channels): kênh ra thứ i chỉ phụ thuộc kênh vào thứ i,
        #    nên số kênh ra đi theo lớp trước chứ không tự cắt theo |γ| của nó.
        #    Ví dụ lớp trước cắt 64 -> 40 thì DWConv cũng tự còn 40 kênh.
        if isinstance(m, DWConv):
            ignore.add(_bn_name(name, "bn"))  # khóa DWConv khai báo tường minh
        elif isinstance(m, Conv) and isinstance(getattr(m, "conv", None), nn.Conv2d):
            conv = m.conv
            if conv.groups > 1 and conv.groups == conv.in_channels:  # Conv thường nhưng thực chất là depthwise
                ignore.add(_bn_name(name, "bn"))

        # 6. Conv ra của C3k (model.N.m.K.cv3): đầu ra là nhánh C3k đi vào phép nối của khối C3k2 bên ngoài,
        #    nên giữ nguyên. Ví dụ "model.6.m.0.cv3" giữ 64 kênh trong phép nối 27 + 38 + 64 = 129.
        if isinstance(m, nn.BatchNorm2d) and re.match(r"model\.\d+\.m\.\d+\.cv3\.bn$", name):
            ignore.add(name)

    return ignore


def is_prunable_block_output(name: str, module: nn.Module) -> bool:
    """Whether module is a block output whose final BN can be pruned."""
    return isinstance(module, Conv) and not (
        isinstance(module.conv, nn.Conv2d) and module.conv.groups > 1 and module.conv.groups == module.conv.in_channels
    )
