"""Quick sanity check without Streamlit:  python tests/smoke_test.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference import Settings, TreeLiteEngine, model_dir  # noqa: E402
from src.preprocessing import SCENARIOS  # noqa: E402

engine = TreeLiteEngine(model_dir())
img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
for scen in SCENARIOS:
    for mode in ("fast", "auto", "always"):
        p = engine.predict(img, Settings(mode=mode, tau=engine.default_tau, scenario=scen))
        assert abs(p.probs.sum() - 1) < 1e-4, "probabilities must sum to 1"
        print(f"{scen:15s} {mode:7s} -> {engine.classes[p.top1]:28s} {p.confidence:.3f} {p.route}")
if engine.has_onnx:
    a = engine.predict(img, Settings(mode="fast", use_onnx=False)).probs_main
    b = engine.predict(img, Settings(mode="fast", use_onnx=True)).probs_main
    print("max |PyTorch - ONNX| =", float(np.abs(a - b).max()))
print("OK")
