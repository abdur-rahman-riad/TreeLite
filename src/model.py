"""TreeLiteNet architecture (identical to the training notebook, section 6)."""
from typing import Sequence

import torch
import torch.nn as nn

HEADS = ("main", "l3a", "l3b")


class ECA(nn.Module):
    """Efficient channel attention."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = torch.sigmoid(self.conv(x.mean((2, 3)).unsqueeze(1))).squeeze(1)
        return x * w[:, :, None, None]


class MBBlock(nn.Module):
    """Inverted residual: 1x1 expand -> 3x3 depthwise -> ECA -> 1x1 project."""

    def __init__(self, cin: int, cout: int, stride: int = 1, expand: int = 4):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.body = nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.Hardswish(),
            nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.Hardswish(),
            ECA(),
            nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.body(x)
        return x + y if self.use_res else y


class TreeLiteNet(nn.Module):
    def __init__(self, num_classes: int, heads: Sequence[str] = HEADS, drop: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.Hardswish())
        self.s1 = nn.Sequential(MBBlock(24, 32, 2, 2))
        self.s2 = nn.Sequential(MBBlock(32, 48, 2, 3), MBBlock(48, 48, 1, 3))
        self.s3 = nn.Sequential(MBBlock(48, 96, 2, 4), MBBlock(96, 96), MBBlock(96, 96))
        self.s4 = nn.Sequential(MBBlock(96, 128, 2, 4), MBBlock(128, 128))
        self.feat_dim = 48 + 96 + 128
        self.bn, self.drop = nn.BatchNorm1d(self.feat_dim), nn.Dropout(drop)
        self.heads = nn.ModuleDict({h: nn.Linear(self.feat_dim, num_classes) for h in heads})

    def features(self, x):
        f3 = self.s2(self.s1(self.stem(x)))
        f4 = self.s3(f3)
        f5 = self.s4(f4)
        return torch.cat([f3.mean((2, 3)), f4.mean((2, 3)), f5.mean((2, 3))], 1)

    def forward(self, x, head: str = "main"):
        return self.heads[head](self.drop(self.bn(self.features(x))))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
