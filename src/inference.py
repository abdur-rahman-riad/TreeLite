"""Model loading and the cascade (fast path -> automatic L3a + L3b escalation)."""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .model import TreeLiteNet, count_params
from .preprocessing import SCENARIOS, VIEWS, denorm, load_image

CKPT_NAME = "treelite_cascade.pt"
ONNX_NAME = "treelite_cascade_fast.onnx"
DEFAULT_FUSE = (0.4, 0.3, 0.3)
MODES = {
    "auto": "Auto cascade (escalate when unsure)",
    "fast": "Fast path only",
    "always": "Always run full cascade",
}


def model_dir() -> Path:
    env = os.environ.get("TREELITE_MODEL_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "models"


@dataclass
class Settings:
    mode: str = "auto"
    tau: float = 0.95
    weights: Tuple[float, float, float] = DEFAULT_FUSE
    small_px: int = 64
    use_onnx: bool = False
    scenario: str = "Clean"


@dataclass
class Prediction:
    probs: np.ndarray
    probs_main: np.ndarray
    probs_l3a: Optional[np.ndarray]
    probs_l3b: Optional[np.ndarray]
    escalated: bool
    reason: str
    orig_side: int
    latency_ms: float
    views: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def top1(self) -> int:
        return int(self.probs.argmax())

    @property
    def confidence(self) -> float:
        return float(self.probs.max())

    @property
    def route(self) -> str:
        return "L3a + L3b" if self.escalated else "Fast"


class TreeLiteEngine:
    def __init__(self, directory: Path):
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        ckpt_path = directory / CKPT_NAME
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.classes: List[str] = list(ckpt["classes"])
        self.temperature: float = float(ckpt["temperature"])
        self.default_tau: float = float(ckpt["tau"])
        self.config: dict = dict(ckpt.get("config", {}))
        self.net = TreeLiteNet(len(self.classes))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.params = count_params(self.net)
        self.ckpt_path, self.ckpt_mb = ckpt_path, ckpt_path.stat().st_size / 1e6
        self.torch_version = ckpt.get("torch", "unknown")

        self.onnx = None
        self.onnx_error: Optional[str] = None
        onnx_path = directory / ONNX_NAME
        self.onnx_path = onnx_path
        if onnx_path.exists():
            try:
                import onnxruntime as ort
                self.onnx = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            except Exception as e:  # missing package or bad file: app keeps working with PyTorch
                self.onnx_error = str(e)
        else:
            self.onnx_error = "file not found"

    @property
    def has_onnx(self) -> bool:
        return self.onnx is not None

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _main_probs(self, vm: torch.Tensor, use_onnx: bool) -> np.ndarray:
        if use_onnx and self.onnx is not None:
            logits = torch.from_numpy(self.onnx.run(None, {"image": vm.numpy().astype(np.float32)})[0])
        else:
            logits = self.net(vm, "main")
        return torch.softmax(logits / self.temperature, 1)[0].numpy()

    @torch.no_grad()
    def _head_probs(self, v: torch.Tensor, head: str) -> np.ndarray:
        return torch.softmax(self.net(v, head), 1)[0].numpy()

    @torch.no_grad()
    def predict(self, img, s: Settings, with_views: bool = False) -> Prediction:
        t0 = time.perf_counter()
        x, orig = load_image(img)
        deg_fast, deg_esc = SCENARIOS[s.scenario]
        xf = deg_fast(x) if deg_fast else x
        xe = deg_esc(x) if deg_esc else x

        vm = VIEWS["main"](xf)
        pm = self._main_probs(vm, s.use_onnx)
        conf, small = float(pm.max()), orig < s.small_px
        if s.mode == "fast":
            escalate, reason = False, "fast path only"
        elif s.mode == "always":
            escalate, reason = True, "forced"
        elif conf < s.tau:
            escalate, reason = True, f"confidence {conf:.2f} < τ {s.tau:.2f}"
        elif small:
            escalate, reason = True, f"small image ({orig}px < {s.small_px}px)"
        else:
            escalate, reason = False, f"confidence {conf:.2f} ≥ τ {s.tau:.2f}"

        pa = pb = None
        views: Dict[str, np.ndarray] = {}
        probs = pm
        va = vb = None
        if escalate:
            va, vb = VIEWS["l3a"](xe), VIEWS["l3b"](xe)
            pa, pb = self._head_probs(va, "l3a"), self._head_probs(vb, "l3b")
            w = np.asarray(s.weights, dtype=np.float64)
            w = w / w.sum()
            probs = w[0] * pm + w[1] * pa + w[2] * pb
        if with_views:
            views["Input"] = xf[0].clamp(0, 255).byte().permute(1, 2, 0).numpy()
            views["Main view"] = denorm(vm)
            if escalate:
                views["L3a view"], views["L3b view"] = denorm(va), denorm(vb)
        return Prediction(probs, pm, pa, pb, escalate, reason, orig,
                          (time.perf_counter() - t0) * 1000, views)


def top_k(probs: np.ndarray, classes: Sequence[str], k: int) -> List[Tuple[str, float]]:
    return [(classes[i], float(probs[i])) for i in np.argsort(-probs)[:k]]
