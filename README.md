# FloraScan

**AI-Powered Plant Pathology Dashboard** — Detect plant diseases from leaf images in real time using a TensorFlow/Keras CNN, complete with **Grad-CAM visual explainability**, tailored remediation plans, and a bold **Neo-Brutalist Field Tool** interface supporting both **Light & Dark modes**.

---

### Light & Dark Mode
| Light Mode | Dark Mode |
| :---: | :---: |
| ![Light Mode](assets/screenshots/scanner-light.png) | ![Dark Mode](assets/screenshots/scanner-dark.png) |

## Screenshots

### Optical Scanner & Grad-CAM
![FloraScan Grad-CAM Scanner](assets/screenshots/gradcam-demo.png)
![FloraScan Grad-CAM Scanner](assets/screenshots/session-summary.png)




## Features

- **15-Class Plant Disease Classification:** Identifies healthy and diseased leaves across **Pepper, Potato, and Tomato** crops using a Convolutional Neural Network trained on the PlantVillage dataset.
- **Optical Scanner & Grad-CAM Explainability:** Interactive crosshair scanner with a one-click **Grad-CAM Heatmap** toggle to visualize the exact leaf regions driving the model's prediction.
- **Dual Input Modes:** Upload leaf images directly from your device (`JPG`, `JPEG`, `PNG`, `WEBP`), capture live photos via webcam, or test instantly using built-in sample leaf buttons.
- **Actionable Care Plans:** Generates severity-coded diagnoses (`Healthy`, `Warning`, `Critical`) alongside a 4-step treatment and prevention checklist.
- **Neo-Brutalist UI with Instant Dark/Light Mode:** High-contrast typography (`Space Grotesk` & `JetBrains Mono`), tactile buttons, and a live **Dark Mode (Night Field Tool)** toggle inside the Settings popover.
- **Model Insights & Session Reporting:** View training accuracy/loss curves, confusion matrices, and a live **Session Summary** with a styled scan log and one-click **CSV report export**.

---

## Tech Stack

- **Frontend / Dashboard:** [Streamlit](https://streamlit.io/) + Custom CSS/HTML
- **Deep Learning:** TensorFlow / Keras (CNN)
- **Data & Imaging:** NumPy, Pandas, Pillow (PIL)
- **Design System:** Neo-Brutalist Field Tool (`Space Grotesk`, `JetBrains Mono`)

---

## Project Structure

```text
FloraScan/
├── .streamlit/
│   └── config.toml                # Streamlit base theme configuration
├── app/
│   ├── app.py                     # Main entry point & navigation bar
│   ├── utils.py                   # Theme CSS, model loading, Grad-CAM, UI helpers
│   └── pages/
│       ├── 1_upload_image.py      # Manual upload & instant sample leaf testing
│       ├── 2_camera_scan.py       # Live camera scanner
│       ├── 3_model_insights.py    # Training history & confusion matrix
│       └── 4_session_summary.py   # Live scan log & CSV export
├── assets/
│   └── samples/                   # Optional sample leaf images for quick testing
├── models/
│   ├── plant_disease_model.keras  # Trained CNN model
│   └── class_names.json           # Standardized 15 class labels
├── outputs/
│   ├── training_history.png       # Accuracy & loss curves
│   └── confusion_matrix.png       # Test-set confusion matrix
├── src/
│   └── train.py                   # Model training script
└── README.md
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/raj-endra-kushwah/AI-Based-Crop-Disease-Prediction-System
cd AI-Based-Crop-Prediction-System
```

### 2. Install Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install streamlit tensorflow pillow numpy pandas
```

### 3. (Optional) Train the Model
If `models/plant_disease_model.keras` and `models/class_names.json` are not yet generated, run:
```bash
python src/train.py
```

### 4. (Optional) Add Sample Leaves
Drop 2–4 leaf images (`.jpg`, `.png`, `.webp`) into `assets/samples/`. **Quick Test Sample** buttons will appear automatically on the Scanner page.

### 5. Launch FloraScan
```bash
streamlit run app/app.py
```
Open your browser at **`http://localhost:8501`**.

---

## Supported Crops & Conditions (15 Classes)

| Crop | Conditions |
| :--- | :--- |
| **Pepper Bell** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-spotted), Target Spot, Tomato Yellow Leaf Curl Virus, Tomato Mosaic Virus, Healthy |

---

## Usage Tips

- **Grad-CAM Heatmap:** Toggle **"Show Grad-CAM Heatmap (AI Focus Area)"** above the Optical Scanner to see where the CNN focused its attention.
- **Theme Switcher:** Click **Settings** in the top navigation bar to toggle instantly between **Light Mode** (Cream Field Tool) and **Dark Mode** (Night Field Tool).
- **Adjust Thresholds:** Use the **Settings** sliders to control how many top predictions are displayed and set your confidence warning threshold.

---

## License

This project is open source and available under the [MIT License](LICENSE).