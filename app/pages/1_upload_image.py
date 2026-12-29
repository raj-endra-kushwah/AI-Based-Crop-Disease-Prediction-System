import streamlit as st
from utils import get_sample_images, render_hero, run_prediction_ui

render_hero(
    "Optical Scanner // Manual Upload",
    "Upload a clear leaf photo (JPG, JPEG, PNG) or test instantly with a sample leaf below.",
)

uploaded = st.file_uploader("Choose a leaf image from your device", type=["jpg", "jpeg", "png", "webp"])

samples = get_sample_images()
if samples:
    st.markdown("**Quick Test Samples:**")
    cols = st.columns(min(len(samples), 4))
    for i, (label, path) in enumerate(samples[:4]):
        with cols[i]:
            if st.button(f"Sample: {label}", use_container_width=True, key=f"sample_{i}"):
                st.session_state["active_sample"] = (path, label)

if uploaded is not None:
    st.session_state.pop("active_sample", None)
    run_prediction_ui(uploaded, "Upload")
elif "active_sample" in st.session_state:
    path, label = st.session_state["active_sample"]
    run_prediction_ui(path, f"Sample ({label})")
else:
    st.info("Drop or browse for a Pepper, Potato, or Tomato leaf image to get started.")