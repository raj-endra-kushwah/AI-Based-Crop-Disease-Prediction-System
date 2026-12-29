import base64
import io
import json
import os
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = os.path.join("models", "plant_disease_model.keras")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")
TRAINING_PLOT_PATH = os.path.join("outputs", "training_history.png")
CONFUSION_MATRIX_PATH = os.path.join("outputs", "confusion_matrix.png")
SAMPLES_DIR = os.path.join("assets", "samples")
IMG_SIZE = (128, 128)

CARE_TIPS = {
    "healthy": {
        "badge": "HEALTHY // NO THREAT",
        "color": "#a3e635",
        "summary": "No disease detected. Maintain routine field care and weekly checks.",
        "actions": [
            ("WATER AT BASE", "Maintain consistent watering at soil level to keep foliage dry."),
            ("IMPROVE AIRFLOW", "Keep good spacing and light pruning around the canopy."),
            ("WEEKLY INSPECTION", "Check leaf undersides regularly for early spots or pests."),
            ("BALANCED NUTRITION", "Feed with organic compost or balanced crop fertilizer."),
        ],
    },
    "blight": {
        "badge": "WARNING // BLIGHT",
        "color": "#fb923c",
        "summary": "Fungal or oomycete infection causing dark, expanding lesions on leaves.",
        "actions": [
            ("REMOVE INFECTED LEAVES", "Prune and safely discard affected lower leaves (do not compost)."),
            ("APPLY BIO-FUNGICIDE", "Use a copper-based fungicide or bio-fungicide immediately."),
            ("WATER ROOT ZONE ONLY", "Avoid overhead irrigation and keep foliage dry."),
            ("SANITIZE TOOLS", "Disinfect pruning shears and clear debris between plants."),
        ],
    },
    "spot": {
        "badge": "WARNING // LEAF SPOT",
        "color": "#fb923c",
        "summary": "Bacterial or fungal leaf spot causing dark or water-soaked lesions.",
        "actions": [
            ("AVOID WET CONTACT", "Do not handle plants while leaves are wet to stop spread."),
            ("DISINFECT SHEARS", "Clean tools with alcohol between every crop plant."),
            ("CLEAR FALLEN DEBRIS", "Remove infected fallen leaves from around the root zone."),
            ("PROTECTIVE SPRAY", "Apply preventive copper or bio-fungicide in humid weather."),
        ],
    },
    "mold": {
        "badge": "WARNING // LEAF MOLD",
        "color": "#fb923c",
        "summary": "Thrives in high humidity, warm temperatures, and low airflow.",
        "actions": [
            ("INCREASE VENTILATION", "Open airflow around the canopy and reduce humidity."),
            ("PRUNE LOWER LEAVES", "Trim dense lower foliage near the soil line."),
            ("DRIP IRRIGATE ONLY", "Water strictly at the base; avoid misting leaves."),
            ("REMOVE SEVERE FOLIAGE", "Bag and dispose of heavily infected leaves."),
        ],
    },
    "virus": {
        "badge": "CRITICAL // VIRUS",
        "color": "#f87171",
        "summary": "Viral infection causing curling, yellowing, or mosaic leaf patterns.",
        "actions": [
            ("ISOLATE PLANT", "Separate or remove severely infected plants immediately."),
            ("CONTROL VECTORS", "Manage whiteflies, aphids, and thrips carrying the virus."),
            ("STRICT HYGIENE", "Wash hands and sanitize tools before touching healthy crops."),
            ("RESISTANT VARIETIES", "Plant virus-resistant seeds for future seasons."),
        ],
    },
    "mite": {
        "badge": "WARNING // MITES",
        "color": "#fb923c",
        "summary": "Pest activity causing stippling, yellowing, or fine webbing.",
        "actions": [
            ("RINSE UNDERSIDES", "Spray leaf undersides gently with water to dislodge mites."),
            ("APPLY NEEM OIL", "Use neem oil or insecticidal soap thoroughly on leaves."),
            ("ENCOURAGE PREDATORS", "Support natural bio-controls like ladybugs."),
            ("HYDRATE CROP", "Keep plants well-watered to reduce drought stress."),
        ],
    },
    "default": {
        "badge": "ATTENTION // MONITOR",
        "color": "#fbbf24",
        "summary": "Potential stress or disease detected on this leaf.",
        "actions": [
            ("MONITOR CLOSELY", "Watch for spreading spots, lesions, or wilting."),
            ("REMOVE DAMAGED LEAVES", "Prune heavily affected foliage and keep leaves dry."),
            ("CHECK WITH EXPERT", "Consult a local agricultural extension officer if unsure."),
            ("SOIL & TOOL HYGIENE", "Keep soil well-drained and sanitize gardening tools."),
        ],
    },
}


def inject_custom_css():
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0.35rem !important; }

/* Warm cream canvas with graph paper dots */
.stApp {
    background-color: #faf7f0;
    background-image: radial-gradient(#d4cfc2 1.15px, transparent 1.15px);
    background-size: 22px 22px;
    color: #111111 !important;
    font-family: 'Space Grotesk', system-ui, sans-serif;
}
.block-container {
    padding: 1.1rem 1.8rem 2.8rem 1.8rem !important;
    max-width: 1380px !important;
    margin: 0 auto !important;
}

/* Neo-Brutalist Top Header Bar */
.nb-topbar {
    background: #ffffff;
    border: 2.5px solid #111111;
    border-radius: 14px;
    box-shadow: 5px 5px 0px #111111;
    padding: 0.85rem 1.35rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.8rem;
    margin-bottom: 0.9rem;
}
.nb-brand {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #111111;
    font-family: 'Space Grotesk', sans-serif;
}
.nb-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #a3e635;
    border: 2px solid #111111;
    box-shadow: 2px 2px 0px #111111;
    color: #111111;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.nb-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #14532d;
    border: 1.5px solid #111111;
    display: inline-block;
}
/* Neo-Brutalist Scan Log Table (Light Mode) */
.nb-table-wrap {
    overflow-x: auto;
    border: 2.5px solid #111111;
    border-radius: 10px;
    box-shadow: 4px 4px 0px #111111;
    background: #ffffff;
    margin-bottom: 1rem;
}
.nb-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.9rem;
}
.nb-table th {
    background: #f2ede1;
    color: #111111;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    text-align: left;
    padding: 0.75rem 1rem;
    border-bottom: 2.5px solid #111111;
}
.nb-table td {
    padding: 0.7rem 1rem;
    border-bottom: 1.5px solid #d4cfc2;
    color: #111111;
    font-weight: 600;
}
.nb-table tr:last-child td { border-bottom: none; }
.nb-badge-ok {
    background: #a3e635;
    color: #111111;
    border: 1.5px solid #111111;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
}
.nb-badge-bad {
    background: #fb923c;
    color: #111111;
    border: 1.5px solid #111111;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
}
/* Tactile Press-Down Physics on Nav Links & Popover */
div[data-testid="stPageLink"] a,
div[data-testid="stPopover"] > button {
    height: 46px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #ffffff !important;
    border: 2.5px solid #111111 !important;
    border-radius: 10px !important;
    box-shadow: 4px 4px 0px #111111 !important;
    transition: transform 0.1s ease, box-shadow 0.1s ease, background 0.12s ease !important;
    width: 100% !important;
}
div[data-testid="stPageLink"] a p,
div[data-testid="stPageLink"] a span,
div[data-testid="stPopover"] > button p,
div[data-testid="stPopover"] > button span {
    color: #111111 !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-family: 'Space Grotesk', sans-serif !important;
}
div[data-testid="stPageLink"] a:hover,
div[data-testid="stPopover"] > button:hover {
    background: #a3e635 !important;
    transform: translate(-1px, -1px) !important;
    box-shadow: 5px 5px 0px #111111 !important;
}
div[data-testid="stPageLink"] a:active,
div[data-testid="stPopover"] > button:active {
    transform: translate(3px, 3px) !important;
    box-shadow: 0px 0px 0px #111111 !important;
}

/* KPI Bento Strip */
.nb-kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem;
    margin: 0.9rem 0 1.15rem 0;
}
.nb-kpi {
    background: #ffffff;
    border: 2.5px solid #111111;
    border-radius: 12px;
    box-shadow: 4px 4px 0px #111111;
    padding: 0.8rem 1rem;
    transition: transform 0.12s ease;
}
.nb-kpi:hover { transform: translate(-1px, -1px); }
.nb-kpi.lime { background: #ecfccb; }
.nb-kpi.orange { background: #ffedd5; }
.nb-kpi-label {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #3f3f46;
    font-family: 'JetBrains Mono', monospace;
}
.nb-kpi-val {
    font-size: 1.5rem;
    font-weight: 800;
    color: #111111;
    margin-top: 0.2rem;
    line-height: 1.15;
    font-family: 'JetBrains Mono', monospace;
}
.nb-kpi-val.sm { font-size: 1rem; font-family: 'Space Grotesk', sans-serif; }
@media (max-width: 900px) { .nb-kpi-row { grid-template-columns: repeat(2, 1fr); } }

/* Hero Card */
.nb-hero {
    background: #ffffff;
    border: 2.5px solid #111111;
    border-left: 10px solid #a3e635;
    border-radius: 12px;
    box-shadow: 4px 4px 0px #111111;
    padding: 0.95rem 1.25rem;
    margin: 0.4rem 0 1rem 0;
}
.nb-hero h1 {
    margin: 0;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    color: #111111 !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.nb-hero p {
    margin: 0.2rem 0 0 0;
    font-size: 0.9rem !important;
    font-weight: 600;
    color: #3f3f46 !important;
}

/* Main Panel Card */
.nb-panel {
    background: #ffffff;
    border: 2.5px solid #111111;
    border-radius: 14px;
    box-shadow: 5px 5px 0px #111111;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}
.nb-panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #111111;
    border-bottom: 2px solid #111111;
    padding-bottom: 0.55rem;
    margin-bottom: 0.9rem;
    font-family: 'JetBrains Mono', monospace;
}
.nb-tag-active { color: #16a34a; }

/* Dashed Crosshair Optical Scanner */
.nb-scanner-frame {
    position: relative;
    background: #faf7f0;
    border: 2px solid #111111;
    border-radius: 10px;
    padding: 1.35rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.nb-scanner-frame::before {
    content: "";
    position: absolute;
    left: 0; right: 0; top: 50%;
    border-top: 1.5px dashed #52525b;
    pointer-events: none;
}
.nb-scanner-frame::after {
    content: "";
    position: absolute;
    top: 0; bottom: 0; left: 50%;
    border-left: 1.5px dashed #52525b;
    pointer-events: none;
}
.nb-target-box {
    position: relative;
    z-index: 2;
    border: 2.5px solid #111111;
    background: #ffffff;
    box-shadow: 4px 4px 0px #111111;
    max-width: 100%;
}
.nb-target-box img {
    display: block;
    width: 100%;
    max-height: 320px;
    object-fit: cover;
}
.nb-detect-label {
    position: absolute;
    top: -13px;
    left: 50%;
    transform: translateX(-50%);
    color: #111111;
    border: 2px solid #111111;
    box-shadow: 2px 2px 0px #111111;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.18rem 0.65rem;
    border-radius: 4px;
    white-space: nowrap;
    font-family: 'JetBrains Mono', monospace;
}
.nb-res-chip {
    position: relative;
    z-index: 2;
    margin-top: 0.85rem;
    background: #ffffff;
    border: 2px solid #111111;
    padding: 0.18rem 0.6rem;
    font-size: 0.7rem;
    font-weight: 800;
    color: #111111;
    box-shadow: 2px 2px 0px #111111;
    font-family: 'JetBrains Mono', monospace;
}

/* Diagnosis & Action Stack */
.nb-diag-title {
    font-size: 1.45rem;
    font-weight: 700;
    text-transform: uppercase;
    color: #111111;
    line-height: 1.2;
    margin: 0.2rem 0 0.55rem 0;
}
.nb-conf-badge {
    display: inline-block;
    border: 2px solid #111111;
    box-shadow: 2px 2px 0px #111111;
    border-radius: 999px;
    padding: 0.24rem 0.8rem;
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    color: #111111;
    margin-bottom: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
}
.nb-action-card {
    background: #faf7f0;
    border: 2px solid #111111;
    border-radius: 8px;
    box-shadow: 3px 3px 0px #111111;
    padding: 0.6rem 0.85rem;
    margin-bottom: 0.6rem;
    transition: transform 0.1s ease, box-shadow 0.1s ease;
}
.nb-action-card:hover {
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0px #111111;
}
.nb-action-head {
    font-size: 0.86rem;
    font-weight: 700;
    text-transform: uppercase;
    color: #111111;
}
.nb-action-idx {
    color: #ea580c;
    margin-right: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 800;
}
.nb-action-desc {
    font-size: 0.82rem;
    color: #3f3f46;
    font-weight: 500;
    margin-top: 0.15rem;
}

/* Probability Bars */
.nb-prob-row { margin-bottom: 0.45rem; }
.nb-prob-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    font-weight: 700;
    color: #111111;
    margin-bottom: 0.15rem;
    font-family: 'JetBrains Mono', monospace;
}
.nb-prob-track {
    width: 100%;
    height: 11px;
    background: #e5e7eb;
    border: 1.5px solid #111111;
    border-radius: 4px;
    overflow: hidden;
}
.nb-prob-fill { height: 100%; border-right: 1.5px solid #111111; }

/* Uploader, Alerts, Buttons & Metrics */
div[data-testid="stFileUploader"] section {
    background: #ffffff !important;
    border: 2.5px dashed #111111 !important;
    border-radius: 12px !important;
    box-shadow: 4px 4px 0px #111111 !important;
}
div[data-testid="stFileUploader"] section button {
    background: #a3e635 !important;
    color: #111111 !important;
    border: 2px solid #111111 !important;
    box-shadow: 2px 2px 0px #111111 !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace !important;
}
/* High-contrast st.info / st.warning / st.success / st.error (Light Mode) */
.stApp div[data-testid="stAlert"],
.stApp div[data-testid="stAlertContainer"] {
    background: #ffedd5 !important;
    border: 2.5px solid #111111 !important;
    box-shadow: 3px 3px 0px #111111 !important;
    border-radius: 10px !important;
}
.stApp div[data-testid="stAlert"] p,
.stApp div[data-testid="stAlert"] span,
.stApp div[data-testid="stAlert"] div,
.stApp div[data-testid="stAlert"] strong,
.stApp div[data-testid="stAlertContainer"] p,
.stApp div[data-testid="stAlertContainer"] span,
.stApp div[data-testid="stAlertContainer"] strong {
    color: #111111 !important;
    font-weight: 700 !important;
}
div[data-testid="stDownloadButton"] button:active,
div[data-testid="stButton"] button:active {
    transform: translate(3px, 3px) !important;
    box-shadow: 0px 0px 0px #111111 !important;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 2.5px solid #111111;
    border-radius: 12px;
    box-shadow: 4px 4px 0px #111111;
    padding: 0.9rem 1.1rem;
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)
    if st.session_state.get("dark_mode", False):
        dark_css = """
<style>
.stApp {
    background-color: #121215 !important;
    background-image: radial-gradient(#2a2a32 1.15px, transparent 1.15px) !important;
    color: #f4f4f5 !important;
}

/* Native Streamlit text, labels, toggles, sliders, captions & popovers */
.stApp p,
.stApp span,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp li,
div[data-testid="stMarkdownContainer"] *,
div[data-testid="stWidgetLabel"] *,
div[data-testid="stToggle"] *,
div[data-testid="stSlider"] *,
div[data-testid="stCaptionContainer"] *,
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] small,
div[data-testid="stPopoverBody"] * {
    color: #f4f4f5 !important;
}

div[data-testid="stPopoverBody"] {
    background: #1b1b1f !important;
    border: 2px solid #e4e4e7 !important;
}

/* Keep badges & electric-lime buttons crisp black text on bright backgrounds */
.nb-status-pill,
.nb-status-pill *,
.nb-conf-badge,
.nb-detect-label,
div[data-testid="stFileUploader"] section button,
div[data-testid="stFileUploader"] section button * {
    color: #111111 !important;
}

/* Panels, KPI cards, Hero, Nav & Uploader surfaces */
.nb-topbar,
.nb-kpi,
.nb-hero,
.nb-panel,
.nb-target-box,
.nb-res-chip,
div[data-testid="stFileUploader"] section,
div[data-testid="stMetric"],
div[data-testid="stPageLink"] a,
div[data-testid="stPopover"] > button {
    background: #1b1b1f !important;
    border-color: #e4e4e7 !important;
    box-shadow: 4px 4px 0px #000000 !important;
}
.nb-brand,
.nb-kpi-val,
.nb-hero h1,
.nb-panel-head,
.nb-diag-title,
.nb-action-head,
.nb-prob-head,
.nb-res-chip,
div[data-testid="stPageLink"] a p,
div[data-testid="stPageLink"] a span,
div[data-testid="stPopover"] > button p,
div[data-testid="stPopover"] > button span,
div[data-testid="stMetricValue"],
div[data-testid="stMetricLabel"] {
    color: #f4f4f5 !important;
}
.nb-kpi-label,
.nb-hero p,
.nb-action-desc {
    color: #a1a1aa !important;
}
.nb-kpi.lime {
    background: #1f2e12 !important;
    border-color: #a3e635 !important;
}
.nb-kpi.orange {
    background: #331e0e !important;
    border-color: #fb923c !important;
}
.nb-scanner-frame,
.nb-action-card {
    background: #141417 !important;
    border-color: #52525b !important;
    box-shadow: 3px 3px 0px #000000 !important;
}
.nb-panel-head {
    border-bottom-color: #3f3f46 !important;
}
.nb-prob-track {
    background: #27272a !important;
    border-color: #e4e4e7 !important;
}
div[data-testid="stPageLink"] a:hover,
div[data-testid="stPopover"] > button:hover {
    background: #a3e635 !important;
    border-color: #a3e635 !important;
}
div[data-testid="stPageLink"] a:hover p,
div[data-testid="stPageLink"] a:hover span,
div[data-testid="stPopover"] > button:hover p,
div[data-testid="stPopover"] > button:hover span {
    color: #111111 !important;
}
div[data-testid="stFileUploader"] section button {
    background: #a3e635 !important;
    border-color: #111111 !important;
}
/* High-contrast st.info / st.warning / st.success / st.error (Dark Mode) */

/* Neo-Brutalist Scan Log Table (Dark Mode) */
.nb-table-wrap {
    background: #1b1b1f !important;
    border-color: #e4e4e7 !important;
    box-shadow: 4px 4px 0px #000000 !important;
}
.nb-table th {
    background: #141417 !important;
    color: #a1a1aa !important;
    border-bottom-color: #3f3f46 !important;
}
.nb-table td {
    color: #f4f4f5 !important;
    border-bottom-color: #27272a !important;
}
.stApp div[data-testid="stAlert"],
.stApp div[data-testid="stAlertContainer"] {
    background: #2a1d11 !important;
    border: 2.5px solid #fb923c !important;
    box-shadow: 3px 3px 0px #000000 !important;
}
.stApp div[data-testid="stAlert"] p,
.stApp div[data-testid="stAlert"] span,
.stApp div[data-testid="stAlert"] div,
.stApp div[data-testid="stAlert"] strong,
.stApp div[data-testid="stAlertContainer"] p,
.stApp div[data-testid="stAlertContainer"] span,
.stApp div[data-testid="stAlertContainer"] strong {
    color: #ffedd5 !important;
    font-weight: 700 !important;
}
/* Fix Download Report CSV & regular buttons in Dark Mode */
.stApp div[data-testid="stDownloadButton"] button,
.stApp div[data-testid="stButton"] button {
    background: #a3e635 !important;
    color: #111111 !important;
    border: 2.5px solid #e4e4e7 !important;
    box-shadow: 3px 3px 0px #000000 !important;
}
.stApp div[data-testid="stDownloadButton"] button *,
.stApp div[data-testid="stButton"] button * {
    color: #111111 !important;
    font-weight: 800 !important;
}
.stApp div[data-testid="stDownloadButton"] button:hover,
.stApp div[data-testid="stButton"] button:hover {
    background: #bef264 !important;
    transform: translate(-1px, -1px) !important;
    box-shadow: 4px 4px 0px #000000 !important;
}

/* Fix Settings popover button at ANY nesting depth in Dark Mode */
.stApp div[data-testid="stPopover"] button,
.stApp div[data-testid="stPopover"] button[kind="secondary"],
.stApp div[data-testid="stPopover"] [data-testid="stBaseButton-secondary"] {
    background-color: #1b1b1f !important;
    background: #1b1b1f !important;
    border: 2.5px solid #e4e4e7 !important;
    box-shadow: 4px 4px 0px #000000 !important;
    color: #f4f4f5 !important;
}
.stApp div[data-testid="stPopover"] button p,
.stApp div[data-testid="stPopover"] button span,
.stApp div[data-testid="stPopover"] button div,
.stApp div[data-testid="stPopover"] button svg {
    background: transparent !important;
    color: #f4f4f5 !important;
    fill: #f4f4f5 !important;
}
.stApp div[data-testid="stPopover"] button:hover,
.stApp div[data-testid="stPopover"] button[aria-expanded="true"] {
    background-color: #a3e635 !important;
    background: #a3e635 !important;
    border-color: #a3e635 !important;
}
.stApp div[data-testid="stPopover"] button:hover *,
.stApp div[data-testid="stPopover"] button[aria-expanded="true"] * {
    color: #111111 !important;
    fill: #111111 !important;
}
.stApp div[data-testid="stPopover"] > button p,
.stApp div[data-testid="stPopover"] > button span,
.stApp div[data-testid="stPopover"] > button div,
.stApp div[data-testid="stPopover"] > button svg {
    background: transparent !important;
    color: #f4f4f5 !important;
    fill: #f4f4f5 !important;
}
.stApp div[data-testid="stPopover"] > button:hover,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] {
    background-color: #a3e635 !important;
    border-color: #a3e635 !important;
}
.stApp div[data-testid="stPopover"] > button:hover p,
.stApp div[data-testid="stPopover"] > button:hover span,
.stApp div[data-testid="stPopover"] > button:hover div,
.stApp div[data-testid="stPopover"] > button:hover svg,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] p,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] span,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] div,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] svg {
    background: transparent !important;
    color: #111111 !important;
    fill: #111111 !important;
}
.stApp div[data-testid="stPopover"] > button:hover,
.stApp div[data-testid="stPopover"] > button:hover p,
.stApp div[data-testid="stPopover"] > button:hover span,
.stApp div[data-testid="stPopover"] > button:hover div,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"],
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] p,
.stApp div[data-testid="stPopover"] > button[aria-expanded="true"] span {
    background: #a3e635 !important;
    color: #111111 !important;
    border-color: #a3e635 !important;
}
</style>
"""
        st.markdown(dark_css, unsafe_allow_html=True)


def render_kpi_row():
    history = st.session_state.get("history", [])
    total = len(history)
    avg_conf = f"{sum(x['Confidence (%)'] for x in history) / total:.1f}%" if total else "—"
    threats = [f"{x['Condition']} ({x['Crop']})" for x in history if x["Status"] == "Diseased"]
    top_threat = Counter(threats).most_common(1)[0][0] if threats else "ALL CLEAR"

    html = (
        '<div class="nb-kpi-row">'
        f'<div class="nb-kpi"><div class="nb-kpi-label">Scans Today</div><div class="nb-kpi-val">{total}</div></div>'
        f'<div class="nb-kpi lime"><div class="nb-kpi-label">Avg Confidence</div><div class="nb-kpi-val">{avg_conf}</div></div>'
        f'<div class="nb-kpi orange"><div class="nb-kpi-label">Top Threat</div><div class="nb-kpi-val sm">{top_threat}</div></div>'
        '<div class="nb-kpi"><div class="nb-kpi-label">CNN Classes</div><div class="nb-kpi-val">15</div></div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str):
    st.markdown(
        f'<div class="nb-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_live_leaves():
    pass


def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "conf_threshold" not in st.session_state:
        st.session_state.conf_threshold = 60
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False


@st.cache_resource
def load_model_and_classes():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_NAMES_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def format_class_name(raw_name: str) -> tuple[str, str]:
    """Cleanly splits all 15 PlantVillage class naming formats."""
    name = raw_name.strip()
    if "___" in name:
        crop, condition = name.split("___", 1)
        crop = crop.replace("__", " ").replace("_", " ").strip()
        condition = condition.replace("_", " ").strip()
        return crop.title(), condition.title()

    lower = name.lower()
    for prefix in ("pepper__bell", "pepper_bell", "tomato", "potato"):
        if lower.startswith(prefix):
            crop = prefix.replace("__", " ").replace("_", " ").title()
            condition = name[len(prefix):].lstrip("_").replace("_", " ").strip().title()
            return crop, condition or "Unknown"

    return "Crop", name.replace("_", " ").strip().title()


def get_care_tips(raw_name: str) -> dict:
    name_lower = raw_name.lower()
    if "healthy" in name_lower:
        return CARE_TIPS["healthy"]
    for key in ("blight", "spot", "mold", "virus", "mite"):
        if key in name_lower:
            return CARE_TIPS[key]
    return CARE_TIPS["default"]


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32)
    return np.expand_dims(img_array, axis=0)


def image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_gradcam_overlay(model, img_array: np.ndarray, orig_image: Image.Image, class_idx: int) -> Image.Image | None:
    """Computes a Grad-CAM heatmap overlay for both Sequential and Functional Keras models."""
    try:
        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

        # Find the last Conv2D layer index (supports top-level Sequential/Functional layers)
        last_conv_idx = None
        for i, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_idx = i

        if last_conv_idx is None:
            return None

        with tf.GradientTape() as tape:
            x = img_tensor
            conv_out = None
            for i, layer in enumerate(model.layers):
                x = layer(x, training=False)
                if i == last_conv_idx:
                    conv_out = x
                    tape.watch(conv_out)
            loss = x[:, class_idx]

        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None

        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        hm = heatmap.numpy()

        # High-contrast Jet-like colormap (no cv2 dependency needed)
        r = np.clip(1.5 - np.abs(4 * hm - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * hm - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * hm - 1), 0, 1)
        hm_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        hm_img = Image.fromarray(hm_rgb).resize(orig_image.size, Image.BILINEAR)
        return Image.blend(orig_image.convert("RGB"), hm_img, alpha=0.45)
    except Exception as e:
        st.caption(f"Grad-CAM debug: {e}")
        return None


def get_sample_images() -> list[tuple[str, str]]:
    """Returns (label, filepath) pairs for any sample images placed in assets/samples/."""
    if not os.path.isdir(SAMPLES_DIR):
        return []
    valid = (".jpg", ".jpeg", ".png", ".webp")
    items = []
    for fname in sorted(os.listdir(SAMPLES_DIR)):
        if fname.lower().endswith(valid):
            label = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ").title()
            items.append((label, os.path.join(SAMPLES_DIR, fname)))
    return items


def run_prediction_ui(image_file, source_label: str):
    model, class_names = load_model_and_classes()
    if model is None:
        st.error("Model or class names not found in `models/`. Please run `python src/train.py` first.")
        return

    top_k = min(st.session_state.top_k, len(class_names))
    conf_threshold = st.session_state.conf_threshold

    image = Image.open(image_file).convert("RGB")
    input_tensor = preprocess_image(image)
    with st.spinner("Scanning leaf sample..."):
        preds = model.predict(input_tensor, verbose=0)[0]

    top_indices = np.argsort(preds)[::-1][:top_k]
    best_idx = top_indices[0]
    best_raw = class_names[best_idx]
    crop, condition = format_class_name(best_raw)
    best_conf = float(preds[best_idx] * 100)
    is_healthy = "healthy" in best_raw.lower()
    tips = get_care_tips(best_raw)

    # Save to session history
    file_name = getattr(image_file, "name", os.path.basename(str(image_file)))
    entry_id = f"{file_name}_{best_raw}_{best_conf:.2f}"
    if not st.session_state.history or st.session_state.history[-1]["_id"] != entry_id:
        st.session_state.history.append(
            {
                "_id": entry_id,
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Source": source_label,
                "File": file_name,
                "Crop": crop,
                "Condition": condition,
                "Status": "Healthy" if is_healthy else "Diseased",
                "Confidence (%)": round(best_conf, 2),
            }
        )

    col_scan, col_diag = st.columns([1.05, 1], gap="medium")

    # LEFT: Neo-Brutalist Crosshair Optical Scanner + Grad-CAM Toggle
    with col_scan:
        show_cam = st.toggle("Show Grad-CAM Heatmap (AI Focus Area)", value=False)
        display_img = image
        mode_tag = "OPTICAL"
        if show_cam:
            overlay = make_gradcam_overlay(model, input_tensor, image, int(best_idx))
            if overlay is not None:
                display_img = overlay
                mode_tag = "GRAD-CAM"
            else:
                st.caption("Grad-CAM unavailable for this model architecture.")

        img_b64 = image_to_base64(display_img)
        scan_html = (
            '<div class="nb-panel">'
            '<div class="nb-panel-head">'
            f'<span>OPTICAL SCANNER <span class="nb-tag-active">[{mode_tag}]</span></span>'
            f'<span>{source_label.upper()}</span>'
            '</div>'
            '<div class="nb-scanner-frame">'
            '<div class="nb-target-box">'
            f'<div class="nb-detect-label" style="background:{tips["color"]};">{condition.upper()} DETECTED</div>'
            f'<img src="data:image/png;base64,{img_b64}" alt="Scanned leaf" />'
            '</div>'
            f'<div class="nb-res-chip">{IMG_SIZE[0]}×{IMG_SIZE[1]}PX  •  LOCKED</div>'
            '</div>'
            '</div>'
        )
        st.markdown(scan_html, unsafe_allow_html=True)

    # RIGHT: Bold Diagnosis + Stacked Action Cards
    with col_diag:
        actions_html = "".join(
            f'<div class="nb-action-card">'
            f'<div class="nb-action-head"><span class="nb-action-idx">[{i + 1}]</span> {heading}</div>'
            f'<div class="nb-action-desc">{desc}</div>'
            f'</div>'
            for i, (heading, desc) in enumerate(tips["actions"])
        )

        bars_html = ""
        for rank, idx in enumerate(top_indices):
            c_name, cond_name = format_class_name(class_names[idx])
            pct = float(preds[idx] * 100)
            bar_color = tips["color"] if rank == 0 else "#a3e635"
            bars_html += (
                f'<div class="nb-prob-row">'
                f'<div class="nb-prob-head"><span>{c_name} — {cond_name}</span><span>{pct:.1f}%</span></div>'
                f'<div class="nb-prob-track"><div class="nb-prob-fill" style="width:{max(pct, 1)}%;background:{bar_color};"></div></div>'
                f'</div>'
            )

        diag_html = (
            '<div class="nb-panel">'
            f'<div class="nb-panel-head"><span>DIAGNOSIS</span><span>{tips["badge"]}</span></div>'
            f'<div class="nb-diag-title">{crop} — {condition}</div>'
            f'<div class="nb-conf-badge" style="background:{tips["color"]};">{best_conf:.1f}% CONFIDENCE</div>'
            f'{actions_html}'
            '<div style="border-top:2px solid #111111;margin:0.85rem 0 0.65rem 0;padding-top:0.65rem;">'
            f'<div class="nb-kpi-label" style="margin-bottom:0.45rem;">PROBABILITY BREAKDOWN (TOP {top_k})</div>'
            f'{bars_html}'
            '</div>'
            '</div>'
        )
        st.markdown(diag_html, unsafe_allow_html=True)

        if best_conf < conf_threshold:
            st.warning(
                f"Confidence ({best_conf:.1f}%) is below your {conf_threshold}% threshold. "
                "Retake with a clearer, well-lit close-up of a single leaf."
            )

        df_hist = pd.DataFrame(st.session_state.history).drop(columns=["_id"])
        st.download_button(
            "Download Report CSV",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="florascan_field_report.csv",
            mime="text/csv",
            use_container_width=True,
        )