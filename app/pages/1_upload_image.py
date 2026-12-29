import streamlit as st
from utils import render_hero, run_prediction_ui

render_hero(
    "📤 Manual Image Upload",
    "Upload a clear leaf photo (JPG, JPEG, or PNG) to detect diseases and view tailored care steps.",
)

uploaded_file = st.file_uploader(
    "Choose a leaf image from your device",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    run_prediction_ui(uploaded_file, source_label="Upload")
else:
    st.info("👆 Drop or browse for a Pepper, Potato, or Tomato leaf image to get started.")