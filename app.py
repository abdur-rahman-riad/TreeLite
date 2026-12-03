"""TreeLite Cascade - Streamlit test bench.

Run:  streamlit run app.py
"""
import io
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.inference import (DEFAULT_FUSE, MODES, Settings, TreeLiteEngine, model_dir, top_k)
from src.preprocessing import SCENARIOS
from src.ui import (empty_state, field_label, header, inject_css, metric_grid, pretty, prob_bars,
                    result_card, section)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_ZIP_IMAGES = 2000

st.set_page_config(page_title="TreeLite Cascade", page_icon="🌳", layout="wide",
                   initial_sidebar_state="collapsed")
inject_css()


# ----------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading model…")
def get_engine(directory: str) -> TreeLiteEngine:
    return TreeLiteEngine(Path(directory))


def normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def open_image(data) -> Optional[Image.Image]:
    try:
        img = Image.open(data)
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        return None


def collect_batch(files) -> List[Tuple[str, Image.Image, Optional[str]]]:
    """Uploaded images and/or zips -> (name, image, folder-label). Folder name is the label for zips."""
    items = []
    for f in files:
        lower = f.name.lower()
        if lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(f.getvalue())) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(IMG_EXT) and "__macosx" not in n.lower()]
                for n in names[:MAX_ZIP_IMAGES]:
                    img = open_image(io.BytesIO(zf.read(n)))
                    parent = Path(n).parent.name
                    if img is not None:
                        items.append((n, img, normalize_name(parent) if parent else None))
        else:
            img = open_image(f)
            if img is not None:
                items.append((f.name, img, None))
    return items


# ----------------------------------------------------------------------------- engine
directory = str(model_dir())
try:
    engine = get_engine(directory)
except Exception as e:  # keep the page usable and tell the user what to fix
    header("TreeLite Cascade")
    st.error(f"Could not load the model from `{directory}`.\n\n{e}")
    st.info("Place `treelite_cascade.pt` (and optionally `treelite_cascade_fast.onnx`) in the `models/` folder, "
            "or set the `TREELITE_MODEL_DIR` environment variable.")
    st.stop()

CLASS_LOOKUP = {normalize_name(c): i for i, c in enumerate(engine.classes)}

# ----------------------------------------------------------------------------- fixed settings
TAU = round(engine.default_tau, 2)     # trained escalation threshold
SMALL_PX = 64                          # images with a shorter side below this always escalate (auto mode)
WEIGHTS = DEFAULT_FUSE                 # fusion weights: main / L3a / L3b
USE_ONNX = False                       # fast path runs in PyTorch
TOP_K = 5

MODE_LABELS = {"auto": "Auto", "fast": "Fast only", "always": "Full cascade"}

# ----------------------------------------------------------------------------- page
header("TreeLite Cascade")
with st.container(key="modebar"):
    m_label, m_control = st.columns([1, 4], gap="medium", vertical_alignment="center")
    with m_label:
        field_label("Inference mode")
    with m_control:
        picked = st.segmented_control("Inference mode", list(MODE_LABELS), format_func=MODE_LABELS.get,
                                      default="auto", key="mode", label_visibility="collapsed")
mode = picked or "auto"

settings = Settings(mode=mode, tau=float(TAU), weights=WEIGHTS, small_px=SMALL_PX, use_onnx=USE_ONNX)
tab_single, tab_batch, tab_lab = st.tabs(["Single image", "Batch test", "Robustness lab"])

# ---------------------------------------------------------------- single image
with tab_single:
    left, right = st.columns([1, 1], gap="large")
    with left, st.container(border=True):
        section("Image", "Upload a photo or use your camera, then optionally simulate a difficult condition.")
        src = st.radio("Source", ["Upload", "Camera"], horizontal=True, key="single_src", label_visibility="collapsed")
        data = (st.file_uploader("Tree image", type=[e.strip(".") for e in IMG_EXT], key="single_up",
                                 label_visibility="collapsed")
                if src == "Upload" else st.camera_input("Take a photo", key="single_cam"))
        scen = st.selectbox("Simulate condition", list(SCENARIOS), key="single_scen",
                            help="Applies the same degradations used in the notebook evaluation.")
        img = open_image(data) if data is not None else None
        if data is not None and img is None:
            st.warning("This file could not be read as an image.")
        if img is not None:
            st.image(img, caption=f"{img.size[0]} × {img.size[1]} px")
    with right:
        if img is None:
            empty_state("No result yet", "Add an image to see the predicted species, routing decision and per-head details.")
        else:
            s = Settings(**{**settings.__dict__, "scenario": scen})
            with st.spinner("Classifying…"):
                pred = engine.predict(img, s, with_views=True)
            result_card(engine.classes[pred.top1], pred.confidence, pred.escalated, pred.reason)
            metric_grid([("Latency", f"{pred.latency_ms:.0f} ms"),
                         ("Fast-path conf.", f"{pred.probs_main.max():.1%}"),
                         ("Original side", f"{pred.orig_side} px")])
            with st.container(border=True):
                section("Top predictions")
                prob_bars(top_k(pred.probs, engine.classes, TOP_K))
            with st.expander("Cascade details"):
                rows = [{"Head": "main (T-scaled)", "Top-1": pretty(engine.classes[int(pred.probs_main.argmax())]),
                         "Confidence": float(pred.probs_main.max())}]
                if pred.escalated:
                    rows += [{"Head": "L3a", "Top-1": pretty(engine.classes[int(pred.probs_l3a.argmax())]),
                              "Confidence": float(pred.probs_l3a.max())},
                             {"Head": "L3b", "Top-1": pretty(engine.classes[int(pred.probs_l3b.argmax())]),
                              "Confidence": float(pred.probs_l3b.max())},
                             {"Head": "fused", "Top-1": pretty(engine.classes[pred.top1]),
                              "Confidence": pred.confidence}]
                st.dataframe(pd.DataFrame(rows), hide_index=True,
                             column_config={"Confidence": st.column_config.ProgressColumn(
                                 "Confidence", min_value=0.0, max_value=1.0, format="%.3f")})
                cols = st.columns(len(pred.views))
                for c, (name, arr) in zip(cols, pred.views.items()):
                    c.image(arr, caption=name)

# ---------------------------------------------------------------- batch
with tab_batch:
    section("Upload images", "Upload several images, or a .zip with one folder per species (folder name = true label) "
                          "to also measure accuracy.")
    files = st.file_uploader("Images or zip", type=[e.strip(".") for e in IMG_EXT] + ["zip"],
                             accept_multiple_files=True, key="batch_up", label_visibility="collapsed")
    if files:
        items = collect_batch(files)
        if not items:
            st.warning("No readable images found.")
        else:
            rows, bar = [], st.progress(0.0, text="Classifying…")
            for i, (name, im, label) in enumerate(items):
                p = engine.predict(im, settings)
                rows.append(dict(file=name, species=engine.classes[p.top1], confidence=p.confidence,
                                 route=p.route, latency_ms=round(p.latency_ms, 1), label=label,
                                 correct=(None if label not in CLASS_LOOKUP else
                                          bool(CLASS_LOOKUP[label] == p.top1))))
                bar.progress((i + 1) / len(items), text=f"Classifying… {i + 1}/{len(items)}")
            bar.empty()
            df = pd.DataFrame(rows)
            summary = [("Images", f"{len(df)}"), ("Escalated", f"{(df.route != 'Fast').mean():.1%}"),
                       ("Mean confidence", f"{df.confidence.mean():.1%}"),
                       ("Mean latency", f"{df.latency_ms.mean():.0f} ms")]
            labelled = df.correct.notna()
            if labelled.any():
                summary.insert(1, ("Accuracy", f"{df.correct[labelled].astype(bool).mean():.2%}"))
            metric_grid(summary)
            show = df.drop(columns=["label"] if not labelled.any() else [])
            show = show.assign(species=show.species.map(pretty))
            st.dataframe(show, hide_index=True, column_config={
                "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, format="%.3f")})
            if labelled.any() and (~df.correct[labelled].astype(bool)).any():
                with st.expander("Misclassified images"):
                    wrong = df[labelled & (df.correct == False)][["file", "label", "species", "confidence"]]  # noqa: E712
                    st.dataframe(wrong.assign(label=wrong.label.map(pretty), species=wrong.species.map(pretty)),
                                 hide_index=True)
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode(),
                               "treelite_batch_results.csv", "text/csv")

# ---------------------------------------------------------------- robustness lab
with tab_lab:
    section("Upload an image", "Run one image through every test condition and compare the fast path with the cascade.")
    data = st.file_uploader("Tree image", type=[e.strip(".") for e in IMG_EXT], key="lab_up",
                            label_visibility="collapsed")
    img = open_image(data) if data is not None else None
    if img is None:
        empty_state("No image yet", "Upload an image to compare results across all test conditions.")
    else:
        rows = []
        for name in SCENARIOS:
            base = dict(settings.__dict__, scenario=name)
            fast = engine.predict(img, Settings(**{**base, "mode": "fast"}))
            casc = engine.predict(img, Settings(**{**base, "mode": settings.mode if settings.mode != "fast" else "auto"}))
            rows.append({"Condition": name,
                         "Fast path": pretty(engine.classes[fast.top1]), "Fast conf.": fast.confidence,
                         "Cascade": pretty(engine.classes[casc.top1]), "Cascade conf.": casc.confidence,
                         "Route": casc.route, "Agree": fast.top1 == casc.top1})
        c1, c2 = st.columns([1, 2], gap="large")
        c1.image(img, caption="Input")
        with c2:
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                "Fast conf.": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                "Cascade conf.": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")})
            changed = sum(not r["Agree"] for r in rows)
            st.caption(f"The cascade changed the prediction in {changed} of {len(rows)} conditions.")
