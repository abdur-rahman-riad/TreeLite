# TreeLite Cascade – Streamlit test bench

A clean, static, responsive Streamlit app for testing the TreeLite cascade model.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Sanity check without the UI: `python tests/smoke_test.py`

## Layout
```
app.py                 UI (tabs: Single image · Batch test · Robustness lab)
src/model.py           TreeLiteNet (same as the notebook)
src/preprocessing.py   image loading, main / L3a / L3b views, test degradations
src/inference.py       model loading, cascade routing, optional ONNX fast path
src/ui.py              CSS + small HTML components
models/                treelite_cascade.pt, treelite_cascade_fast.onnx
.streamlit/config.toml light theme
```

## Features
- **Single image** – upload or camera, simulate tiny / dim / overexposed conditions, top-k bars, routing reason, per-head details and views.
- **Batch test** – many images or a `.zip` with one folder per species (folder name = label) → accuracy, escalation rate, CSV download.
- **Robustness lab** – fast path vs cascade across all test conditions for one image.
- **Mode selector** – auto / fast only / full cascade, shown in the main page. All other settings (τ, small-image limit, fusion weights, top-k) are fixed.

## Notes
- The `.pt` checkpoint holds all three heads plus the calibrated temperature and τ; the ONNX file exports the **main (fast) head only**, so the L3 heads always run in PyTorch.
- Use another model folder with `TREELITE_MODEL_DIR=/path/to/models streamlit run app.py`.
- Preprocessing mirrors the notebook (192 px decode → contrast stretch → resize). Images are EXIF-rotated first, which the notebook does not do.
