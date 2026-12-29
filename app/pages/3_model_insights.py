import os

import streamlit as st
from utils import CONFUSION_MATRIX_PATH, TRAINING_PLOT_PATH, render_hero

render_hero(
    "Model Insights & Evaluation",
    "CNN training accuracy/loss curves and test-set confusion matrix across all 15 PlantVillage classes.",
)

col1, col2 = st.columns(2, gap="medium")
with col1:
    st.markdown(
        '<div class="nb-panel"><div class="nb-panel-head"><span>TRAINING HISTORY</span><span>EPOCHS</span></div>',
        unsafe_allow_html=True,
    )
    if os.path.exists(TRAINING_PLOT_PATH):
        st.image(TRAINING_PLOT_PATH, use_container_width=True)
    else:
        st.warning("`outputs/training_history.png` not found. Run `python src/train.py` to generate it.")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown(
        '<div class="nb-panel"><div class="nb-panel-head"><span>CONFUSION MATRIX</span><span>TEST SET</span></div>',
        unsafe_allow_html=True,
    )
    if os.path.exists(CONFUSION_MATRIX_PATH):
        st.image(CONFUSION_MATRIX_PATH, use_container_width=True)
    else:
        st.warning("`outputs/confusion_matrix.png` not found. Run `python src/train.py` to generate it.")
    st.markdown("</div>", unsafe_allow_html=True)