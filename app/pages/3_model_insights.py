import os
import streamlit as st
from utils import (
    CONFUSION_MATRIX_PATH,
    TRAINING_PLOT_PATH,
    format_class_name,
    load_model_and_classes,
    render_hero,
)

render_hero(
    "📊 Model Insights & Confusion Matrix",
    "Review how your CNN trained, inspect misclassifications, and browse supported crop classes.",
)

col1, col2 = st.columns(2, gap="large")
with col1:
    st.subheader("Training Accuracy & Loss")
    if os.path.exists(TRAINING_PLOT_PATH):
        st.image(TRAINING_PLOT_PATH, caption="outputs/training_history.png", use_container_width=True)
    else:
        st.warning("Training curve not found. Run `python src/train.py` to generate `outputs/training_history.png`.")

with col2:
    st.subheader("Confusion Matrix (Test Set)")
    if os.path.exists(CONFUSION_MATRIX_PATH):
        st.image(CONFUSION_MATRIX_PATH, caption="outputs/confusion_matrix.png", use_container_width=True)
    else:
        st.warning("Confusion matrix not found. Run `python src/train.py` to generate `outputs/confusion_matrix.png`.")

st.divider()
_, class_names = load_model_and_classes()
if class_names:
    st.subheader(f"Supported Classes ({len(class_names)})")
    cols = st.columns(3)
    for i, raw in enumerate(class_names):
        crop, condition = format_class_name(raw)
        color = "#16a34a" if "healthy" in raw.lower() else "#d97706"
        cols[i % 3].markdown(
            f'<div style="background:white; border-left:4px solid {color}; padding:0.55rem 0.8rem; '
            f'border-radius:8px; margin-bottom:0.5rem; box-shadow:0 1px 4px rgba(0,0,0,0.04);">'
            f'<b>{crop}</b> — {condition}</div>',
            unsafe_allow_html=True,
        )