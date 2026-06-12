"""Streamlit UI for golden berry ripeness classification.

Run:
    streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from golden_berry.inference import (CLASS_NAMES, Prediction, load_model,
                                    predict, select_device)

PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_REGISTRY = {
    "MobileNetV2 (edge / fast)": {
        "arch": "mobilenet_v2",
        "weights": MODELS_DIR / "mobilenet_v2_best.pt",
    },
    "ResNet50 (strong baseline)": {
        "arch": "resnet50",
        "weights": MODELS_DIR / "resnet50_best.pt",
    },
    "Custom CNN (4-block)": {
        "arch": "custom_cnn",
        "weights": MODELS_DIR / "custom_cnn_best.pt",
    },
}


@st.cache_resource(show_spinner=False)
def _load(arch: str, weights_path: str):
    device = select_device()
    model = load_model(arch, Path(weights_path), device)
    return model, device


def _verdict_block(pred: Prediction, model_name: str) -> None:
    emoji = "🟡" if pred.label == "ripe" else "🟢"
    st.markdown(f"### {emoji} **{pred.label.upper()}**  ·  {pred.confidence * 100:.1f}% confidence")
    st.caption(f"Model: {model_name} · {pred.latency_ms:.1f} ms")
    for cls in CLASS_NAMES:
        st.write(f"**{cls}** — {pred.probs[cls] * 100:.2f}%")
        st.progress(pred.probs[cls])


def main() -> None:
    st.set_page_config(page_title="Golden Berry Ripeness", page_icon="🫐", layout="centered")
    st.title("Golden Berry Ripeness Classifier")
    st.write(
        "Upload an image of a *Physalis peruviana* (golden berry / cape gooseberry) "
        "and the CNN will classify it as **ripe** or **unripe**."
    )

    with st.sidebar:
        st.header("Model")
        mode = st.radio("Mode", ["Single model", "Compare all three"], index=0)
        chosen = None
        if mode == "Single model":
            chosen = st.selectbox("Architecture", list(MODEL_REGISTRY.keys()), index=0)
        st.caption(f"Device: `{select_device()}`")

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Drag in a photo (JPG / PNG / WebP) to get a prediction.")
        return

    image = Image.open(uploaded)
    st.image(image, caption=uploaded.name, use_container_width=True)

    if mode == "Single model":
        spec = MODEL_REGISTRY[chosen]
        if not spec["weights"].exists():
            st.error(f"Missing weights file: `{spec['weights']}`")
            return
        with st.spinner("Classifying..."):
            model, device = _load(spec["arch"], str(spec["weights"]))
            pred = predict(model, image, device)
        _verdict_block(pred, chosen)
        return

    st.subheader("Model comparison")
    cols = st.columns(len(MODEL_REGISTRY))
    for col, (name, spec) in zip(cols, MODEL_REGISTRY.items()):
        with col:
            if not spec["weights"].exists():
                st.error(f"Missing: {spec['weights'].name}")
                continue
            model, device = _load(spec["arch"], str(spec["weights"]))
            pred = predict(model, image, device)
            _verdict_block(pred, name)


if __name__ == "__main__":
    main()
