# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Custom modules for the improved YOLO11 (HMAB + BiFPN-CSAF + EMA-Decoupled Head).

Three innovations vs. the official YOLO11 (the Loss stays as the framework default, CIoU):
    1. Backbone : HMAB  - Hybrid Mixed Attention Block (DWConv local branch + Focused Linear
                          Attention global branch -> concat -> 1x1 PWConv -> residual).
    2. Neck     : BiFPNConcat (learnable weighted fusion) + CSAB (cross-scale attention block).
    3. Head     : DetectEMA - YOLO11 decoupled head with EMA attention injected into the
                          classification / regression branches.

All classes are plain nn.Modules; registration happens in ultralytics/nn/tasks.py.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

__all__ = ("FocusedLinearAttention", "HMAB", "EMA", "CSAB", "BiFPNConcat", "DetectEMA")


def _largest_divisor(channels: int, k: int) -> int:
    """Return the largest g <= k that divides channels (>=1). Keeps grouped ops valid."""
    g = min(k, channels)
    while channels % g != 0:
        g -= 1
    return max(g, 1)


# ------------------------------------------------------------------------------------------------ #
# 1. HMAB - Hybrid Mixed Attention Block (Backbone)
# ------------------------------------------------------------------------------------------------ #
class FocusedLinearAttention(nn.Module):
    """Focused Linear Attention with linear complexity O(N * d^2).

    FLatten-Transformer style: ReLU feature map + power focusing + L2 direction normalization,
    aggregated as O = phi(Q) @ (phi(K)^T @ V) with a Z^-1 normalizer, plus a depth-wise conv on V
    to restore feature rank/diversity. Channels are reduced to ~c/2 internally for efficiency.
    """

    def __init__(self, dim: int, focusing_factor: int = 3):
        super().__init__()
        self.dim = dim
        self.d = max(dim // 2, 8)
        self.focusing_factor = focusing_factor
        self.eps = 1e-6
        self.q = nn.Conv2d(dim, self.d, 1, bias=False)
        self.k = nn.Conv2d(dim, self.d, 1, bias=False)
        self.v = nn.Conv2d(dim, self.d, 1, bias=False)
        self.dwc = nn.Conv2d(self.d, self.d, 3, padding=1, groups=self.d)  # rank restoration on V
        self.proj = nn.Conv2d(self.d, dim, 1, bias=False)

    def forward(self, x):
        b, _, h, w = x.shape
        d = self.d
        q = self.q(x).flatten(2).transpose(1, 2)  # (b, n, d)
        k = self.k(x).flatten(2).transpose(1, 2)
        v = self.v(x).flatten(2).transpose(1, 2)

        # focused mapping: positive feature map + power focusing
        q = (F.relu(q) + self.eps) ** self.focusing_factor
        k = (F.relu(k) + self.eps) ** self.focusing_factor
        # preserve direction (numerical stability for the power)
        q = q / (q.norm(dim=-1, keepdim=True) + self.eps)
        k = k / (k.norm(dim=-1, keepdim=True) + self.eps)

        kv = k.transpose(1, 2) @ v  # (b, d, d)
        z = 1.0 / (q @ k.sum(dim=1, keepdim=True).transpose(1, 2) + self.eps)  # (b, n, 1)
        out = (q @ kv) * z  # (b, n, d)

        out = out.transpose(1, 2).reshape(b, d, h, w)
        out = out + self.dwc(v.transpose(1, 2).reshape(b, d, h, w))  # rank restoration
        return self.proj(out)


class _HMABBlock(nn.Module):
    """Single HMAB block: local (DWConv-BN-SiLU) + global (FLA) -> concat -> 1x1 -> residual."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.proj_in = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.local = nn.Sequential(
            nn.Conv2d(c2, c2, 3, 1, 1, groups=c2, bias=False),  # DWConv 3x3
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.glob = FocusedLinearAttention(c2)
        self.pw = Conv(2 * c2, c2, 1)  # PWConv 1x1 after concat

    def forward(self, x):
        x = self.proj_in(x)
        out = self.pw(torch.cat([self.local(x), self.glob(x)], 1))
        return x + out  # residual


class HMAB(nn.Module):
    """Hybrid Mixed Attention Block, repeated n (= L) times. Captures local detail + global
    long-range dependency at linear complexity."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        self.m = nn.Sequential(*(_HMABBlock(c1 if i == 0 else c2, c2) for i in range(n)))

    def forward(self, x):
        return self.m(x)


# ------------------------------------------------------------------------------------------------ #
# 2. BiFPN-CSAF - Neck (learnable weighted fusion + cross-scale attention)
# ------------------------------------------------------------------------------------------------ #
class BiFPNConcat(nn.Module):
    """BiFPN-style learnable weighted fusion, then concatenation along the channel dim.

    Each input feature map is scaled by a learnable normalized weight before being concatenated,
    realizing the learnable weighted fusion (the circled-plus) in the BiFPN-CSAF neck. Output
    channels = sum of input channels, so it is a drop-in replacement for Concat.
    """

    def __init__(self, n: int = 2, dimension: int = 1):
        super().__init__()
        self.n = n
        self.d = dimension
        self.w = nn.Parameter(torch.ones(n, dtype=torch.float32), requires_grad=True)
        self.eps = 1e-4

    def forward(self, x):
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)  # normalize weights to sum to 1
        return torch.cat([w[i] * x[i] for i in range(len(x))], self.d)


class EMA(nn.Module):
    """Efficient Multi-Scale Attention (channel-preserving).

    Cross-spatial learning over channel groups via H/W directional pooling (1x1 branch) and a
    parallel 3x3 branch, fused with softmax-weighted matrix multiplication. Output has the same
    shape as the input, so it can be inserted anywhere without changing channel bookkeeping.
    """

    def __init__(self, channels: int, factor: int = 8):
        super().__init__()
        self.groups = _largest_divisor(channels, factor)
        gc = channels // self.groups
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(gc, gc)
        self.conv1x1 = nn.Conv2d(gc, gc, kernel_size=1)
        self.conv3x3 = nn.Conv2d(gc, gc, kernel_size=3, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        gx = x.reshape(b * self.groups, -1, h, w)
        x_h = self.pool_h(gx)
        x_w = self.pool_w(gx).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(gx * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(gx)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (x11 @ x12 + x21 @ x22).reshape(b * self.groups, 1, h, w)
        return (gx * weights.sigmoid()).reshape(b, c, h, w)


class CSAB(nn.Module):
    """Cross-Scale Attention Block: 1x1 projection -> scale-aware (EMA) attention -> 3x3 conv.

    Adaptively aggregates the fused multi-scale features at a neck node. Single-input module
    (operates on the already-fused tensor): c1 -> c2.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1)
        self.att = EMA(c2)
        self.cv2 = Conv(c2, c2, 3)

    def forward(self, x):
        return self.cv2(self.att(self.cv1(x)))


# ------------------------------------------------------------------------------------------------ #
# 3. DetectEMA - Dynamic Decoupled Head with EMA attention
# ------------------------------------------------------------------------------------------------ #
class DetectEMA(Detect):
    """YOLO11 decoupled detection head with EMA attention injected at the front of every
    classification and regression branch.

    The decoupling and the (TaskAligned) dynamic label assignment already exist in YOLO11; the
    novelty here is the task-aware EMA attention that highlights discriminative regions before the
    branch convolutions. EMA is channel-preserving, so the rest of the Detect logic (DFL, stride
    inference, bias init, loss, export) is reused unchanged.
    """

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        super().__init__(nc, reg_max, end2end, ch)
        self.cv2 = nn.ModuleList(nn.Sequential(EMA(x), *list(self.cv2[i])) for i, x in enumerate(ch))
        self.cv3 = nn.ModuleList(nn.Sequential(EMA(x), *list(self.cv3[i])) for i, x in enumerate(ch))
        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)
