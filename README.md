# 🩺 PneumoAI Diagnostics — Multimodal Pneumonia Classification

A multimodal deep learning system that classifies chest X-rays into **Normal**, **Bacterial Pneumonia**, or **Viral Pneumonia** by fusing a MobileNetV2 image branch with structured clinical lab data (WBC, CRP, SpO2, body temperature). Deployed as an interactive Streamlit application with Grad-CAM explainability and automated PDF report generation.

> **Capstone Project — AI Course**
> 
> **Team Members:**
> - 🧑‍💻 **Tarek Mohamed** · [LinkedIn Profile](https://www.linkedin.com/in/tarek-mohamed-ezzat-7625a435b)
> - 🧑‍💻 **Galal Essam** · [LinkedIn Profile](https://www.linkedin.com/in/galal-zaid880?utm_source=share_via&utm_content=profile&utm_medium=member_android)
> - 👩‍💻 **Habiba Youssef** · [LinkedIn Profile](https://www.linkedin.com/in/habiba-osama-5aaa11329?utm_source=share_via&utm_content=profile&utm_medium=member_ios)

---

## 📌 1. Problem Statement

Chest X-ray interpretation alone can be ambiguous — early-stage bacterial and viral pneumonia often present with overlapping radiographic patterns, and radiologist availability is limited in many clinical settings. Relying on the image alone discards clinically relevant signal that's already collected at triage (white blood cell count, CRP, oxygen saturation, temperature).

**PneumoAI Diagnostics** addresses this by fusing the radiograph with the patient's vital/lab panel in a single model, aiming to:
- Provide a fast, consistent second opinion for triage support.
- Distinguish *bacterial* vs *viral* pneumonia, not just "pneumonia vs normal" — a distinction with real treatment implications (antibiotics vs supportive care).
- Make the decision explainable via Grad-CAM, and generate a clinician-readable PDF summary.

> ⚠️ **Disclaimer:** This is an educational/portfolio project, not a certified medical device. It must not be used for real clinical decision-making.

---

## 📊 2. Dataset

- **Source:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Kaggle, downloaded via the Kaggle API.
- **Classes:** `Normal`, `Bacterial Pneumonia`, `Viral Pneumonia` — the source dataset ships as 2 folders (`NORMAL` / `PNEUMONIA`); the 3rd class split was recovered by parsing `bacteria` / `virus` out of the original filenames.
- **Split sizes:**

  | Split | Normal | Bacterial | Viral | Total |
  |---|---|---|---|---|
  | Train | 1,341 | 2,530 | 1,345 | 5,216 |
  | Validation | 8 | 8 | 0 | 16 |
  | Test | 234 | 242 | 148 | 624 |

  > ⚠️ The validation split shipped with this Kaggle dataset is extremely small (16 images, 0 viral cases) — this is a known limitation of the source data, not a pipeline bug. `EarlyStopping`/`ReduceLROnPlateau` are monitored on `val_auc`, so this small split should be treated as a rough training signal rather than a reliable checkpoint metric. All reported metrics below are on the 624-image **test** split.

- **Image properties:** all JPEG, heights 127–2,713 px, widths 384–2,916 px, 3 channels, ~1.18 GB on disk. Resized to 224×224 for the model.

- **Clinical features:** `wbc`, `crp`, `spo2`, `temperature`.
  > ⚠️ **Important — these are synthetically simulated, not real paired patient labs.** The source Kaggle dataset only contains images. For each image, clinical values are sampled from class-conditioned physiological ranges (e.g. bacterial pneumonia → high WBC/CRP, low SpO2, high fever) plus Gaussian noise, and 15% of samples have their clinical vector intentionally zeroed out to simulate missing data at deployment time. This means the "multimodal fusion" demonstrates the *architecture and pipeline* for combining imaging + tabular clinical data, but the clinical signal itself is a designed proxy, not measured lab results. This should be stated clearly in any presentation of this project.

- **Preprocessing:**
  - Images resized to 224×224, preprocessed with `mobilenet_v2.preprocess_input` (scaled to [-1, 1]); training images augmented with random horizontal flip, brightness, and contrast jitter.
  - Clinical features min-max normalized (fit on the training split only) using stats stored in [`normalizer_stats.json`](normalizer_stats.json):

    | Feature | Min | Max |
    |---|---|---|
    | WBC | 3.54 | 31.18 |
    | CRP | 0.00 | 211.31 |
    | SpO2 | 84.48 | 100.02 |
    | Temperature | 36.02 | 41.15 |

---

## 🧠 3. Model Architecture & Methodology

A **two-branch fusion model** (`MultimodalPneumoniaNet`):

1. **Image branch** — MobileNetV2 (ImageNet-pretrained, `include_top=False`) → `GlobalAveragePooling2D` → a 1,280-d embedding. Initially frozen, then fine-tuned (see training scheme below). The final conv layer (`out_relu`) is used for Grad-CAM.
2. **Clinical branch** — MLP over the 4 normalized lab values: `Dense(64, relu) → BatchNorm → Dropout(0.2) → Dense(32, relu)`.
3. **Fusion head** — the image embedding (1,280-d) and clinical embedding (32-d) are concatenated, then passed through `Dense(256, relu) → BatchNorm → Dropout(0.5) → Dense(64, relu) → Dense(3, softmax)`.

**Training scheme** — two-phase transfer learning:
- **Phase 1 (head training):** MobileNetV2 backbone frozen; train fusion head for up to 10 epochs, `lr = 1e-3`.
- **Phase 2 (fine-tuning):** unfreeze the top 30 layers of the MobileNetV2 backbone; continue training for up to 12 epochs, `lr = 1e-5` (conservative, to avoid destroying pretrained features).
- **Loss:** categorical cross-entropy · **Optimizer:** Adam · **Monitored metric:** validation AUC.
- **Callbacks:** `EarlyStopping` (patience 6, restores best weights), `ReduceLROnPlateau` (factor 0.5, patience 3), `ModelCheckpoint` (saves best weights by `val_auc`).
- **Reproducibility:** global seed fixed at 42 across NumPy, Python `random`, and TensorFlow.

**Explainability:** Grad-CAM is computed on the image branch's last convolutional layer (`out_relu`) to visualize which regions of the X-ray drove the prediction, overlaid as a heatmap next to the original image.

### Evaluation Metrics (Test Set, n = 624)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Normal | 1.00 | 0.91 | 0.95 | 234 |
| Bacterial Pneumonia | 0.93 | 1.00 | 0.96 | 242 |
| Viral Pneumonia | 0.93 | 0.95 | 0.94 | 148 |
| **Accuracy** | | | **0.95** | 624 |
| **Macro avg** | 0.95 | 0.95 | 0.95 | 624 |
| **Weighted avg** | 0.96 | 0.95 | 0.95 | 624 |

> Since the clinical features are simulated per-class (see Dataset section), these metrics reflect performance on a task where the tabular signal is strongly correlated with the label by construction — treat this as a demonstration of the multimodal pipeline rather than a clinically validated result.

The notebook also saves a confusion matrix plot (`evaluation_plots.png`) and training curves (loss/accuracy per epoch). If you export these from Colab, drop them into `assets/` and embed here, e.g.:
```markdown
![Confusion Matrix](assets/evaluation_plots.png)
```

---

## 🖥️ 4. Application Features (Streamlit)

- Upload a chest X-ray (JPEG/PNG) via the sidebar.
- Optionally input clinical lab values (WBC, CRP, SpO2, temperature) — the app can also run image-only.
- Runs the fused model and displays:
  - Predicted class + confidence score
  - A rule-based **clinical severity index** (0–100) derived from vitals/labs
  - Original image + Grad-CAM heatmap side-by-side
- Generates a downloadable, formatted **PDF diagnostic report** (patient info, lab table, classification, images) using ReportLab.
- Graceful **demo mode**: if model/stats files are missing, the app still runs with simulated outputs so the UI can be reviewed without the model artifacts.

---

## 📁 5. Project Structure

```
.
├── app.py                                    # Streamlit application (multimodal inference + UI)
├── multimodal_pneumonia_3class_full.keras    # Trained fusion model (image + clinical branches)
├── normalizer_stats.json                     # Min-max normalization stats for clinical features
├── requirements.txt                          # Python dependencies
├── notebooks/
│   └── demo_final.ipynb                      # Data prep, EDA, model training & evaluation (Colab)
├── assets/                                   # (optional) screenshots, confusion matrix, sample X-rays
├── README.md
├── LICENSE
└── .gitignore
```

> Note: `mainn.py` is renamed to `app.py` in the steps below for clean, conventional naming (matches the run command in this README).

---

## ⚙️ 6. Setup & Installation

### Prerequisites
- Python 3.9–3.11
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`. Ensure `multimodal_pneumonia_3class_full.keras` and `normalizer_stats.json` are in the same directory as `app.py` (or update the `MODEL_PATH` / `STATS_PATH` constants).

---

## 🚀 7. Usage

1. Upload a chest X-ray image from the sidebar.
2. Toggle "Inject Lab Parameters" and enter WBC, CRP, SpO2, and temperature (or leave off for image-only inference).
3. Optionally fill in patient name / medical record ID.
4. Click **Run Diagnostics**.
5. Review the predicted class, confidence, severity index, and Grad-CAM overlay.
6. Click **Generate & Download Standard PDF Report** to export a formatted clinical summary.

---

## 🔍 8. Limitations

- **Clinical features are synthetic, not real measurements** — WBC/CRP/SpO2/temperature are sampled from class-conditioned ranges (with noise) rather than paired with the actual patient scan. Reported test accuracy therefore partly reflects a designed correlation, not real-world clinical signal. This is the single most important caveat to disclose when presenting this project.
- Single-source public dataset (one hospital system, pediatric cohort) — may not generalize to other X-ray machines, age groups, or imaging protocols.
- The validation split is extremely small (16 images, 0 viral cases), so training-time model selection relied on limited validation signal.
- The clinical severity index shown in the app is a simple rule-based heuristic, not a validated clinical scoring system (e.g. not CURB-65 or PSI).
- Not validated against radiologist ground truth beyond the held-out Kaggle test split.
- Not a certified or regulated medical device — for educational/portfolio purposes only.

## 🔭 9. Future Improvements

- Replace simulated clinical features with a dataset that has real paired imaging + lab data (e.g. MIMIC-CXR).
- Expand and diversify the training dataset (multi-institution, multi-age data).
- Add uncertainty estimation / confidence calibration.
- Replace the rule-based severity index with a learned risk model.
- Add batch inference and a REST API endpoint for integration with hospital systems.
- Formal external validation study with a proper held-out validation split.

---

## 🛠️ 10. Tech Stack

- **Modeling:** TensorFlow / Keras, MobileNetV2 transfer learning
- **CV / Explainability:** OpenCV, Grad-CAM
- **Deployment:** Streamlit
- **Reporting:** ReportLab (PDF generation)
- **Language:** Python

---

## 📄 11. License

This project is released under the [MIT License](LICENSE).

---

## 🙋 Author

This Capstone Project was developed and submitted for the **AI Course** at **[NTI]**, 2026.

* 🧑‍💻 **Tarek Mohamed** · [LinkedIn](https://www.linkedin.com/in/tarek-mohamed-ezzat-7625a435b) · [GitHub](https://github.com/tarek-mohamed-11)
* 🧑‍💻 **Galal Essam** · [LinkedIn](https://www.linkedin.com/in/galal-zaid880?utm_source=share_via&utm_content=profile&utm_medium=member_android) · [GitHub](https://github.com/galalzaid880-prog)
* 👩‍💻 **Habiba Youssef** · [LinkedIn](https://www.linkedin.com/in/habiba-osama-5aaa11329?utm_source=share_via&utm_content=profile&utm_medium=member_ios) · [GitHub](https://github.com/habiba12345336)
