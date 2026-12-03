"""Image loading, the three model views and the test degradations (notebook sections 4-5, 8)."""
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

CACHE_SIZE = 192          # images are decoded to this size once, then each view resizes from it
MAIN_SIZE = 128
ESC_SIZE = 192

MEAN_T = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD_T = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def load_image(img: Image.Image) -> Tuple[torch.Tensor, int]:
    """PIL image -> (1,3,192,192) float tensor in 0..255, and the original shorter side in px."""
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    rgb = img.convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1)[None].float()
    return x, min(w, h)


def to_norm(x255: torch.Tensor) -> torch.Tensor:
    return (x255 / 255.0 - MEAN_T) / STD_T


def denorm(v: torch.Tensor) -> np.ndarray:
    """Normalised view tensor -> uint8 HxWx3 (for display)."""
    return ((v * STD_T + MEAN_T) * 255).clamp(0, 255)[0].byte().permute(1, 2, 0).numpy()


def _resize(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def contrast_enhance(x: torch.Tensor, k: float = 2.5) -> torch.Tensor:
    mean = x.mean((1, 2, 3), keepdim=True)
    std = x.std((1, 2, 3), keepdim=True).clamp(min=1.0)
    lo, hi = mean - k * std, mean + k * std
    return ((x - lo) / (hi - lo) * 255.0).clamp(0, 255)


def _preprocess(x: torch.Tensor, size: int) -> torch.Tensor:
    return _resize(contrast_enhance(x), size)


def view_main(x: torch.Tensor) -> torch.Tensor:
    return to_norm(_preprocess(x, MAIN_SIZE))


def view_l3a(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    x = _preprocess(x, ESC_SIZE)
    blur = F.avg_pool2d(x, 5, stride=1, padding=2)
    return to_norm((x + alpha * (x - blur)).clamp(0, 255))


def view_l3b(x: torch.Tensor) -> torch.Tensor:
    x = _preprocess(x, ESC_SIZE)
    chan = x.mean((2, 3), keepdim=True).clamp(min=1.0)
    return to_norm((x * chan.mean(1, keepdim=True) / chan).clamp(0, 255))


VIEWS: Dict[str, Callable] = {"main": view_main, "l3a": view_l3a, "l3b": view_l3b}


# ---- test degradations (same as the notebook's evaluation scenarios) ----
def deg_small(x: torch.Tensor, f: int = 4) -> torch.Tensor:
    h = x.shape[-1]
    y = F.interpolate(x, size=(max(h // f, 4),) * 2, mode="bilinear", antialias=True, align_corners=False)
    return F.interpolate(y, size=(h, h), mode="bilinear", align_corners=False)


def deg_dim(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.55 * torch.tensor([1.15, 1.0, 0.80]).view(1, 3, 1, 1)).clamp(0, 255)


def deg_bright(x: torch.Tensor) -> torch.Tensor:
    return (x * 1.6).clamp(0, 255)


# scenario -> (what the fast path sees, what the escalation path sees)
SCENARIOS: Dict[str, Tuple[Optional[Callable], Optional[Callable]]] = {
    "Clean": (None, None),
    "Tiny tree (x4)": (lambda x: deg_small(x, 4), None),
    "Dim + warm": (deg_dim, deg_dim),
    "Overexposed": (deg_bright, deg_bright),
}
