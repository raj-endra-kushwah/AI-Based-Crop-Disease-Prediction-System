import json
import os
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = os.path.join("models", "plant_disease_model.keras")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")
TRAINING_PLOT_PATH = os.path.join("outputs", "training_history.png")
CONFUSION_MATRIX_PATH = os.path.join("outputs", "confusion_matrix.png")
IMG_SIZE = (128, 128)

CARE_TIPS = {
    "healthy": {
        "badge": "HEALTHY • NO THREAT",
        "color": "#10b981",
        "summary": "This leaf looks vibrant and healthy with no visible signs of disease.",
        "actions": [
            ("Watering", "Maintain consistent watering at the base to keep foliage dry."),
            ("Airflow", "Ensure good spacing and light pruning around the canopy."),
            ("Monitoring", "Inspect leaf undersides weekly for early spots or pests."),
            ("Nutrition", "Feed with balanced organic compost or crop fertilizer."),
        ],
    },
    "blight": {
        "badge": "THREAT LEVEL: HIGH • BLIGHT",
        "color": "#f59e0b",
        "summary": "Fungal or oomycete infection causing dark, expanding lesions on leaves.",
        "actions": [
            ("Immediate Pruning", "Remove and discard infected lower leaves (do not compost)."),
            ("Treatment", "Apply a recommended copper-based or bio-fungicide spray."),
            ("Irrigation Control", "Water strictly at soil level; avoid wetting the foliage."),
            ("Prevention", "Clear plant debris, sanitize tools, and rotate crops next season."),
        ],
    },
    "spot": {
        "badge": "THREAT LEVEL: WARNING • LEAF SPOT",
        "color": "#f59e0b",
        "summary": "Bacterial or fungal leaf spot causing small dark or water-soaked spots.",
        "actions": [
            ("Sanitation", "Avoid touching plants while wet to prevent spreading infection."),
            ("Tool Hygiene", "Disinfect pruning shears with alcohol between plants."),
            ("Debris Cleanup", "Remove fallen leaves around the base of the plant."),
            ("Protection", "Use a preventive copper or bio-fungicide in humid weather."),
        ],
    },
    "mold": {
        "badge": "THREAT LEVEL: WARNING • LEAF MOLD",
        "color": "#a78bfa",
        "summary": "Leaf mold thrives in high humidity, warm temperatures, and low airflow.",
        "actions": [
            ("Ventilation", "Increase airflow and reduce humidity around the canopy."),
            ("Pruning", "Trim lower leaves to open up air circulation near the soil."),
            ("Irrigation", "Water at the root zone and avoid misting the foliage."),
            ("Containment", "Remove severely affected leaves to slow spore spread."),
        ],
    },
    "virus": {
        "badge": "THREAT LEVEL: CRITICAL • VIRUS",
        "color": "#ef4444",
        "summary": "Viral infections often cause leaf curling, yellowing, or mosaic patterns.",
        "actions": [
            ("Isolation", "Isolate or remove severely affected plants to protect neighbors."),
            ("Vector Control", "Control whiteflies, aphids, and thrips carrying the virus."),
            ("Hygiene", "Wash hands and tools before handling healthy crops."),
            ("Prevention", "Use virus-resistant seed varieties for future plantings."),
        ],
    },
    "mite": {
        "badge": "THREAT LEVEL: WARNING • MITES",
        "color": "#f97316",
        "summary": "Pest damage causing stippling, yellowing, or fine webbing on leaves.",
        "actions": [
            ("Rinse", "Spray leaf undersides gently with water to dislodge mites."),
            ("Treatment", "Apply neem oil or insecticidal soap thoroughly on undersides."),
            ("Bio-Control", "Encourage natural predators like ladybugs."),
            ("Hydration", "Keep plants well-watered to reduce drought stress."),
        ],
    },
    "default": {
        "badge": "ATTENTION • MONITOR",
        "color": "#10b981",
        "summary": "Potential stress or disease detected on this leaf.",
        "actions": [
            ("Isolation", "Closely monitor the plant for spreading spots or wilting."),
            ("Pruning", "Remove severely damaged foliage and avoid overhead watering."),
            ("Expert Check", "Consult a local agricultural extension officer if unsure."),
            ("Prevention", "Keep soil well-drained and sanitize gardening tools."),
        ],
    },
}


def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Hide sidebar & default top bar */
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.4rem !important;
        }

        /* Deep obsidian-green optical grid background (LeafGuard AI style) */
        .stApp {
            background-color: #050e0a;
            background-image:
                radial-gradient(circle at 15% 10%, rgba(16, 185, 129, 0.14), transparent 40%),
                radial-gradient(circle at 85% 90%, rgba(5, 150, 105, 0.10), transparent 45%),
                linear-gradient(rgba(16, 185, 129, 0.05) 1px, transparent 1px),
                linear-gradient(90deg, rgba(16, 185, 129, 0.05) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 34px 34px, 34px 34px;
            background-attachment: fixed;
            color: #e2f5ec !important;
        }

        .block-container {
            padding: 1.2rem 2rem 3rem 2rem !important;
            max-width: 1360px !important;
            margin: 0 auto !important;
        }

        /* Top brand bar */
        .top-brand-bar {
            background: rgba(10, 24, 18, 0.92);
            border: 1px solid #163d2e;
            border-radius: 16px;
            padding: 0.85rem 1.4rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.8rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45);
        }
        .brand-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-logo {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background: linear-gradient(135deg, #10b981, #047857);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.45);
        }
        .brand-title {
            font-size: 1.3rem;
            font-weight: 800;
            color: #f0fdf4;
            line-height: 1.1;
        }
        .brand-sub {
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            color: #6ee7b7;
            text-transform: uppercase;
            font-weight: 600;
        }
        .engine-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #6ee7b7;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        @keyframes pulseGlow {
            0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
            50% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
        }
        .live-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #34d399;
            display: inline-block;
            animation: pulseGlow 2s infinite;
        }

        /* Header Navigation Links & Scan Settings Popover */
        div[data-testid="stPageLink"] a,
        div[data-testid="stPopover"] > button {
            height: 46px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(11, 26, 20, 0.95) !important;
            border: 1px solid #1e4d3b !important;
            border-radius: 10px !important;
            transition: all 0.2s ease !important;
            width: 100% !important;
        }
        div[data-testid="stPageLink"] a p,
        div[data-testid="stPageLink"] a span,
        div[data-testid="stPopover"] > button p,
        div[data-testid="stPopover"] > button span {
            color: #d1fae5 !important;
            font-weight: 600 !important;
            font-size: 0.96rem !important;
        }
        div[data-testid="stPageLink"] a:hover,
        div[data-testid="stPopover"] > button:hover {
            background: rgba(16, 185, 129, 0.18) !important;
            border-color: #10b981 !important;
            box-shadow: 0 0 14px rgba(16, 185, 129, 0.28);
            transform: translateY(-1px);
        }

        /* Hero / Section Banner */
        .hero-card {
            background: linear-gradient(135deg, rgba(10, 26, 20, 0.96), rgba(6, 46, 34, 0.88));
            border: 1px solid #1c4a38;
            border-left: 4px solid #10b981;
            border-radius: 16px;
            padding: 1.2rem 1.6rem;
            margin: 0.9rem 0 1.2rem 0;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        }
        .hero-card h1 {
            margin: 0;
            font-size: 1.65rem !important;
            font-weight: 800;
            color: #f0fdf4 !important;
        }
        .hero-card p {
            margin: 0.3rem 0 0 0;
            font-size: 0.98rem !important;
            color: #86efac !important;
        }

        /* Glass KPI Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(11, 26, 20, 0.92);
            border: 1px solid #1a4333;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #10b981;
            transform: translateY(-2px);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9ca3af !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.75rem !important;
            color: #34d399 !important;
            font-weight: 800 !important;
        }

        /* Dark Glass Uploader & Alerts */
        div[data-testid="stFileUploader"] section {
            background: rgba(11, 26, 20, 0.9) !important;
            border: 1.5px dashed #10b981 !important;
            border-radius: 14px !important;
            padding: 1.3rem !important;
        }
        div[data-testid="stFileUploader"] section * {
            color: #d1fae5 !important;
        }
        div[data-testid="stFileUploader"] section button {
            background: #10b981 !important;
            color: #022c22 !important;
            font-weight: 800 !important;
            border: none !important;
            border-radius: 8px !important;
        }
        div[data-testid="stAlert"] {
            background: rgba(11, 26, 20, 0.95) !important;
            border: 1px solid #1c4a38 !important;
            border-left: 5px solid #10b981 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stAlert"] * {
            color: #d1fae5 !important;
        }

        /* Optical Scanner Frame */
        .scanner-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
            color: #e2f5ec;
            font-weight: 700;
            font-size: 1.05rem;
        }
        .status-chip {
            font-size: 0.72rem;
            letter-spacing: 0.1em;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.4);
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }

        /* 2x2 Recommended Care & Action Plan Card */
        .care-card {
            background: rgba(11, 26, 20, 0.95);
            border: 1px solid #1c4a38;
            border-radius: 16px;
            padding: 1.5rem 1.6rem;
            margin-top: 1.2rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.4);
        }
        .care-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: #022c22;
            margin-bottom: 0.6rem;
        }
        .care-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.85rem;
            margin-top: 0.9rem;
        }
        .care-tile {
            background: rgba(5, 14, 10, 0.85);
            border: 1px solid #183e2f;
            border-left: 3px solid #10b981;
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        .care-tile h4 {
            margin: 0 0 0.25rem 0;
            font-size: 0.98rem;
            color: #34d399;
            font-weight: 700;
        }
        .care-tile p {
            margin: 0;
            font-size: 0.9rem;
            color: #d1fae5;
            line-height: 1.45;
        }
        @media (max-width: 768px) {
            .care-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-card">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_live_leaves():
    """Optional subtle no-op so existing imports in app.py keep working cleanly."""
    pass


def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "conf_threshold" not in st.session_state:
        st.session_state.conf_threshold = 60


@st.cache_resource
def load_model_and_classes():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_NAMES_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def format_class_name(raw_name: str) -> tuple[str, str]:
    parts = raw_name.split("___")
    if len(parts) == 2:
        crop = parts[0].replace("__", " ").replace("_", " ").strip()
        condition = parts[1].replace("_", " ").strip()
        return crop, condition
    return "Crop", raw_name.replace("_", " ").strip()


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


def run_prediction_ui(image_file, source_label: str):
    model, class_names = load_model_and_classes()
    if model is None:
        st.error("Model or class names not found in `models/`. Please run `python src/train.py` first.")
        return

    top_k = min(st.session_state.top_k, len(class_names))
    conf_threshold = st.session_state.conf_threshold

    image = Image.open(image_file)
    col_img, col_res = st.columns([1, 1.25], gap="large")

    with col_img:
        st.markdown(
            '<div class="scanner-header"><span>◎ Live Optical Scanner</span>'
            '<span class="status-chip">SCAN • COMPLETE</span></div>',
            unsafe_allow_html=True,
        )
        st.image(image, use_container_width=True)
        st.caption(
            f"Resolution: {image.size[0]}×{image.size[1]}px • Resized: {IMG_SIZE[0]}×{IMG_SIZE[1]}px • Source: {source_label}"
        )

    with col_res:
        with st.spinner("Running CNN pathology scan..."):
            input_tensor = preprocess_image(image)
            preds = model.predict(input_tensor, verbose=0)[0]

        top_indices = np.argsort(preds)[::-1][:top_k]
        best_idx = top_indices[0]
        best_raw = class_names[best_idx]
        crop, condition = format_class_name(best_raw)
        best_conf = float(preds[best_idx] * 100)
        is_healthy = "healthy" in best_raw.lower()

        m1, m2, m3 = st.columns(3)
        m1.metric("Crop", crop)
        m2.metric("Status", "Healthy" if is_healthy else "Threat")
        m3.metric("Confidence", f"{best_conf:.1f}%")

        if best_conf < conf_threshold:
            st.warning(
                f"Confidence ({best_conf:.1f}%) is below your {conf_threshold}% threshold. "
                "Try a clearer, well-lit close-up of a single leaf."
            )

        chart_data = [
            {
                "Class": f"{format_class_name(class_names[i])[0]} — {format_class_name(class_names[i])[1]}",
                "Confidence (%)": round(float(preds[i] * 100), 2),
            }
            for i in top_indices
        ]
        df_chart = pd.DataFrame(chart_data)

        chart = (
            alt.Chart(df_chart)
            .mark_bar(cornerRadiusEnd=6, color="#10b981" if is_healthy else "#f59e0b")
            .encode(
                x=alt.X("Confidence (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Class:N", sort="-x", title=None),
                tooltip=["Class", "Confidence (%)"],
            )
            .properties(height=max(220, top_k * 38), title=f"Probability Breakdown (Top {top_k})")
            .configure(background="transparent")
            .configure_axis(labelColor="#d1fae5", titleColor="#6ee7b7", gridColor="#163d2e")
            .configure_title(color="#f0fdf4", fontSize=14)
        )
        st.altair_chart(chart, use_container_width=True)

    # 2x2 Recommended Care & Action Plan card
    tips = get_care_tips(best_raw)
    tiles_html = "".join(
        f'<div class="care-tile"><h4>{i + 1}. {heading}</h4><p>{desc}</p></div>'
        for i, (heading, desc) in enumerate(tips["actions"])
    )
    st.markdown(
        f"""
        <div class="care-card">
            <span class="care-badge" style="background: {tips['color']};">{tips['badge']}</span>
            <h2 style="margin: 0.1rem 0 0.35rem 0; color: #f0fdf4; font-size: 1.45rem;">
                Recommended Care & Action Plan — {crop}: {condition}
            </h2>
            <p style="color: #9ca3af; margin: 0; font-size: 0.96rem;">{tips['summary']}</p>
            <div class="care-grid">{tiles_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Save to session history
    file_name = getattr(image_file, "name", source_label)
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