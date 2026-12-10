"""Demo: upload a product photo, see the prediction and the Grad-CAM heatmap.

Run:  streamlit run app/streamlit_app.py
Needs models/ (model.pt, model.json, model.int8.onnx) and, for the heatmap, PyTorch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from defect.inference import OnnxDefectClassifier  # noqa: E402

MODELS = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))
RESULTS = Path(os.getenv("RESULTS_DIR", str(ROOT / "results")))

st.set_page_config(page_title="Defect detection", layout="wide")
st.title("Visual defect detection")
st.write(
    "A fine-tuned CNN, exported to ONNX and quantized to INT8, flags defective parts. "
    "The heatmap shows which regions drove the decision."
)


@st.cache_resource
def get_classifier(variant: str) -> OnnxDefectClassifier | None:
    path = MODELS / variant
    return OnnxDefectClassifier(path, MODELS / "model.json") if path.exists() else None


@st.cache_resource
def get_torch_model():
    try:
        from defect.model import load_checkpoint

        return load_checkpoint(MODELS / "model.pt")
    except Exception:  # PyTorch not installed or no checkpoint: no heatmap
        return None


variant = st.sidebar.radio(
    "Model", ["model.int8.onnx", "model.onnx"], format_func=lambda v: "INT8" if "int8" in v else "FP32"
)
classifier = get_classifier(variant)
if classifier is None:
    st.warning(f"{MODELS / variant} not found. Train, export and quantize first (see README).")
    st.stop()

uploaded = st.file_uploader("Product image", type=["png", "jpg", "jpeg", "bmp"])
examples = pd.read_csv(MODELS / "splits.csv").query("split == 'test'") if (MODELS / "splits.csv").exists() else None
if examples is not None:  # splits.csv holds paths from the training machine; keep the ones present here
    examples = examples[examples["path"].map(lambda p: Path(p).exists())]
if uploaded is None and examples is not None and len(examples):
    choice = st.selectbox(
        "...or pick a test image",
        examples["path"].tolist(),
        format_func=lambda p: f"{Path(p).parent.parent.parent.name} / {Path(p).parent.name} / {Path(p).name}",
    )
    image = Image.open(choice)
elif uploaded is not None:
    image = Image.open(uploaded)
else:
    st.stop()

result = classifier.predict(image)
left, right = st.columns(2)
left.image(image, caption="Input", width="stretch")
loaded = get_torch_model()
if loaded is not None:
    from defect.gradcam import grad_cam, overlay

    model, meta = loaded
    right.image(
        overlay(image, grad_cam(model, image, meta["image_size"])),
        caption="Grad-CAM (defect evidence)",
        width="stretch",
    )

color = "red" if result["label"] == "defect" else "green"
st.markdown(f"### :{color}[{result['label'].upper()}]  ·  defect probability {result['defect_probability']:.2f}")
st.caption(f"threshold {result['threshold']} · {result['model']} · {result['latency_ms']} ms on CPU")

if (RESULTS / "benchmark.md").exists():
    with st.expander("Benchmark: PyTorch vs ONNX FP32 vs ONNX INT8"):
        st.markdown((RESULTS / "benchmark.md").read_text())
