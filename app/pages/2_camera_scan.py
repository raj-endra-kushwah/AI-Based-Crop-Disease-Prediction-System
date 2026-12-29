import streamlit as st
from utils import render_hero, run_prediction_ui

render_hero(
    "📷 Live Camera Scan",
    "Capture a leaf directly with your webcam or phone camera for instant CNN analysis.",
)

st.caption("Tip: Place a single leaf against a plain background in bright, even light for best accuracy.")
camera_file = st.camera_input("Take a photo of a leaf")

if camera_file is not None:
    run_prediction_ui(camera_file, source_label="Camera")