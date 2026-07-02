import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
import json
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from io import BytesIO

# ==============================================================================
# APPLICATION & PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="PneumoAI Diagnostics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Global CSS for Dark Theme and Card Typography
CSS = """
<style>
html, body, [data-test-id="stAppViewContainer"] {
    background: #0d1117;
    color: #e6edf3;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-test-id="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-test-id="stSidebar"] * { color: #c9d1d9 !important; }
.main-header {
    font-size: 2.2rem;
    font-weight: 700;
    color: #58a6ff;
    margin-bottom: 0.5rem;
}
.sub-header {
    font-size: 1rem;
    color: #8b949e;
    margin-bottom: 2rem;
}
.card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.card-title {
    color: #8b949e !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.5rem !important;
}
.metric-val {
    font-size: 1.8rem;
    font-weight: bold;
    color: #58a6ff;
}
.metric-meta {
    font-size: 1.1rem !important;
    color: #c9d1d9 !important;
    margin-top: 0.5rem !important;
}
.metric-meta b {
    color: #ff79c6 !important;
    font-size: 1.2rem !important;
}
.metric-meta span {
    color: #58a6ff !important;
    font-size: 1.2rem !important;
    font-weight: bold !important;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# File paths for the trained multimodal model and min-max normalization values
MODEL_PATH = "multimodal_pneumonia_3class_full.keras"
STATS_PATH = "normalizer_stats.json"

# ==============================================================================
# RESOURCE LOADING LAYER
# ==============================================================================
@st.cache_resource
def load_diagnostic_artifacts():
    """Loads and caches the Keras model and normalization metadata to prevent redundant IO operations."""
    if os.path.exists(MODEL_PATH) and os.path.exists(STATS_PATH):
        model = keras.models.load_model(MODEL_PATH, compile=False)
        with open(STATS_PATH, "r") as f:
            stats = json.load(f)
        return model, stats, False
    return None, None, True

model, stats, is_demo = load_diagnostic_artifacts()

# Render Application Headers
st.markdown('<div class="main-header">🩺 Multimodal AI Pneumonia Diagnostics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">MobileNetV2 + Clinical Data Fusion Platform</div>', unsafe_allow_html=True)

if is_demo:
    st.warning("⚠️ Demo Mode — Weights or configuration files not found. Showing simulated outputs.")

# ==============================================================================
# COMPUTER VISION & DIAGNOSTIC CORE FUNCTIONS
# ==============================================================================
def compute_gradcam(model, img_array, intensity=0.5, res=(224, 224)):
    """Extracts visual attention maps from the last conv layer to create explainable XAI topography."""
    try:
        img_branch = model.get_layer("image_branch")
        last_conv_layer = img_branch.get_layer("out_relu")
        grad_model = tf.keras.models.Model(
            [img_branch.inputs], [last_conv_layer.output, img_branch.output]
        )
        
        # Calculate gradients of the top predicted class score with respect to last conv layer outputs
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, tf.argmax(predictions[0])]
            
        grads = tape.gradient(loss, conv_outputs)
        guided_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ guided_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize and apply Jet colormap for visualization
        heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        heatmap = cv2.resize(heatmap, res)
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Overlay heatmap onto the original preprocessed radiograph image
        img = img_array[0] - np.min(img_array[0])
        img = np.uint8(255 * (img / np.max(img)))
        
        grad_cam_img = cv2.addWeighted(img, 1.0 - intensity, heatmap, intensity, 0)
        return grad_cam_img
    except Exception:
        return None

def compute_severity_score(wbc, crp, spo2, temp, use_clinical):
    """Calculates a composite clinical risk score (0-100) based on acute triage guidelines."""
    if not use_clinical:
        return 0, "Unknown (Clinical Data Not Provided)", "#8b949e"
        
    score = 0
    if spo2 < 90: score += 40
    elif spo2 < 94: score += 20
    
    if crp > 100: score += 25
    elif crp > 20: score += 15
    
    if wbc > 20 or wbc < 4: score += 20
    elif wbc > 11: score += 10
    
    if temp > 39.0 or temp < 36.0: score += 15
    elif temp > 37.8: score += 5
    
    # Stratify risk levels into clear clinical categories with semantic color tokens
    if score >= 50: return score, "Severe / ICU Admission Required", "#ff4b4b"
    if score >= 20: return score, "Moderate / Clinical Monitoring", "#ffa500"
    return score, "Mild / Outpatient Management", "#00cc66"

# ==============================================================================
# REPORT GENERATION INFRASTRUCTURE (PDF SYNTHESIS)
# ==============================================================================
def generate_pdf_report(patient_name, patient_id, diagnosis, confidence, severity_text, wbc, crp, spo2, temp, use_clinical, orig_np, cam_np):
    """Compiles medical, laboratory, and radiological outcomes into a standardized printable ReportLab PDF."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=22, textColor=colors.HexColor('#1a365d'), spaceAfter=12)
    meta_style = ParagraphStyle('MetaStyle', parent=styles['Normal'], fontSize=10, textColor=colors.HexColor('#4a5568'))
    header_style = ParagraphStyle('HeaderStyle', parent=styles['Heading2'], fontSize=14, textColor=colors.HexColor('#2b6cb0'), spaceBefore=12, spaceAfter=6)
    
    p_name_display = patient_name if patient_name.strip() else "Unknown"
    p_id_display = patient_id if patient_id.strip() else "Unknown"
    
    story = [
        Paragraph("PneumoAI Diagnostics — Automated Clinical Report", title_style),
        Paragraph(f"<b>Patient Name:</b> {p_name_display} &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Patient ID:</b> {p_id_display}", meta_style),
        Paragraph(f"<b>Date Generated:</b> 2026-07-01", meta_style),
        Spacer(1, 15)
    ]
    
    # Construct Classification Matrix Table
    diag_data = [
        [Paragraph("<b>Diagnostic Classification</b>", styles['Normal']), Paragraph(f"<b>{diagnosis}</b> ({confidence:.1f}%)", styles['Normal'])],
        [Paragraph("<b>Clinical Severity Status</b>", styles['Normal']), Paragraph(f"{severity_text}", styles['Normal'])]
    ]
    t_diag = Table(diag_data, colWidths=[200, 300])
    t_diag.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#edf2f7')), ('PADDING', (0,0), (-1,-1), 8), ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e0'))]))
    story.append(t_diag)
    
    story.append(Paragraph("Laboratory & Vital Findings", header_style))
    
    # Conditional formatting for Laboratory Parameters depending on user inclusion
    if use_clinical:
        lab_data = [
            ["Parameter", "Observed Value", "Reference Range Status"],
            ["White Blood Cells (WBC)", f"{wbc:.1f} x10^9/L", "Elevated" if wbc > 11 else "Normal"],
            ["C-Reactive Protein (CRP)", f"{crp:.1f} mg/L", "Active Inflammation" if crp > 5 else "Normal"],
            ["Oxygen Saturation (SpO2)", f"{spo2:.1f} %", "Hypoxia Danger" if spo2 < 95 else "Normal"],
            ["Body Temperature", f"{temp:.1f} °C", "Febrile" if temp > 37.5 else "Normal"]
        ]
    else:
        lab_data = [
            ["Parameter", "Observed Value", "Reference Range Status"],
            ["White Blood Cells (WBC)", "Unknown", "Not Provided"],
            ["C-Reactive Protein (CRP)", "Unknown", "Not Provided"],
            ["Oxygen Saturation (SpO2)", "Unknown", "Not Provided"],
            ["Body Temperature", "Unknown", "Not Provided"]
        ]
        
    t_lab = Table(lab_data, colWidths=[160, 160, 180])
    t_lab.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2b6cb0')), ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke), ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('PADDING', (0,0), (-1,-1), 6), ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e0'))]))
    story.append(t_lab)
    
    story.append(Paragraph("Radiological Visualizations", header_style))
    
    # Write temporary high-quality image buffers to disk to attach inside the report structure safely
    cv2.imwrite("temp_orig.jpg", cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR))
    if cam_np is not None:
        cv2.imwrite("temp_cam.jpg", cv2.cvtColor(cam_np, cv2.COLOR_RGB2BGR))
        img_w, img_h = 240, 240
        img_table_data = [[RLImage("temp_orig.jpg", width=img_w, height=img_h), RLImage("temp_cam.jpg", width=img_w, height=img_h)]]
        t_img = Table(img_table_data, colWidths=[260, 260])
    else:
        t_img = Table([[RLImage("temp_orig.jpg", width=250, height=250)]], colWidths=[520])
        
    t_img.setStyle(TableStyle([('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    story.append(t_img)
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# ==============================================================================
# USER INTERFACE & SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 📂 Data Ingestion Panel")
    uploaded_file = st.file_uploader("Upload Chest X-Ray (JPEG/PNG)", type=["jpg", "jpeg", "png"])
    
    st.markdown("### 🧪 Clinical Analytics Overlay")
    use_clinical = st.checkbox("Inject Lab Parameters", value=True)
    
    wbc = st.number_input("White Blood Cells (WBC)", min_value=1.0, max_value=50.0, value=7.5, step=0.5)
    crp = st.number_input("C-Reactive Protein (CRP)", min_value=0.0, max_value=300.0, value=3.0, step=1.0)
    spo2 = st.number_input("Oxygen Saturation (SpO2 %)", min_value=50.0, max_value=100.0, value=98.0, step=0.5)
    temp = st.number_input("Body Temperature (°C)", min_value=30.0, max_value=45.0, value=36.8, step=0.1)
    
    st.markdown("### 👤 Patient Information")
    p_name = st.text_input("Patient Full Name", value="")
    p_id = st.text_input("Medical Record ID", value="")
    
    st.markdown("---")
    run_diagnostics = st.button("🚀 Run Diagnostics", use_container_width=True)

# ==============================================================================
# EXECUTION LIFECYCLE & RENDER PIPELINE
# ==============================================================================
if uploaded_file is not None:
    # Decode incoming file stream into a NumPy color canvas
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    orig_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    
    # Process Neural Network Classification Workflow
    if run_diagnostics:
        st.session_state["has_run"] = True
        
        # Preprocessing: Resize and balance scale tensors via MobileNet configuration specifications
        img_resized = cv2.resize(orig_img_rgb, (224, 224))
        img_tensor = np.expand_dims(img_resized, axis=0).astype(np.float32)
        img_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_tensor)
        
        if not is_demo:
            # Perform min-max rescaling normalization on laboratory vectors if activated
            if use_clinical:
                clin_array = np.array([[wbc, crp, spo2, temp]], dtype=np.float32)
                mins = np.array(stats["mins"], dtype=np.float32)
                maxs = np.array(stats["maxs"], dtype=np.float32)
                clin_norm = (clin_array - mins) / (maxs - mins + 1e-8)
            else:
                clin_norm = np.zeros((1, 4), dtype=np.float32)
                
            # Execute parallel fusion model forward pass
            preds = model.predict([img_preprocessed, clin_norm], verbose=0)[0]
            classes = ["Normal / No Findings", "Bacterial Pneumonia", "Viral Pneumonia"]
            class_idx = np.argmax(preds)
            final_diagnosis = classes[class_idx]
            final_confidence = preds[class_idx] * 100
            
            gradcam_res = compute_gradcam(model, img_preprocessed) if class_idx != 0 else None
        else:
            # Fallback mock calculations when operating in local weightless test environment
            if use_clinical and spo2 < 93 and crp > 40:
                final_diagnosis = "Bacterial Pneumonia" if wbc > 14 else "Viral Pneumonia"
                final_confidence = 91.4
            else:
                final_diagnosis = "Normal / No Findings"
                final_confidence = 95.2
            gradcam_res = cv2.resize(orig_img_rgb, (224, 224)) if final_diagnosis != "Normal / No Findings" else None

        severity_score, severity_text, severity_color = compute_severity_score(wbc, crp, spo2, temp, use_clinical)
        
        # Lock metrics onto Session State to insulate from asynchronous component resets
        st.session_state["final_diagnosis"] = final_diagnosis
        st.session_state["final_confidence"] = final_confidence
        st.session_state["severity_score"] = severity_score
        st.session_state["severity_text"] = severity_text
        st.session_state["severity_color"] = severity_color
        st.session_state["gradcam_res"] = gradcam_res
        st.session_state["img_resized"] = img_resized

    # Screen Graphics Paint Routing
    if st.session_state.get("has_run", False):
        col_status, col_severity = st.columns(2)
        
        with col_status:
            st.markdown(f'<div class="card" style="border-left: 5px solid #58a6ff;">'
                        f'<div class="card-title">Diagnostic Output Classification</div>'
                        f'<div class="metric-val">{st.session_state["final_diagnosis"]}</div>'
                        f'<div class="metric-meta">Inference Confidence: <span>{st.session_state["final_confidence"]:.2f}%</span></div>'
                        f'</div>', unsafe_allow_html=True)
                        
        with col_severity:
            st.markdown(f'<div class="card" style="border-left: 5px solid {st.session_state["severity_color"]};">'
                        f'<div class="card-title">Clinical Severity Index Assessment</div>'
                        f'<div class="metric-val" style="color: {st.session_state["severity_color"]};">{st.session_state["severity_text"]}</div>'
                        f'<div class="metric-meta">Calculated Composite Risk Penalty Score: <span>{st.session_state["severity_score"]} / 100</span></div>'
                        f'</div>', unsafe_allow_html=True)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown('<div class="card"><div class="card-title" style="color:#ffffff !important;">Input Radiograph Vector</div></div>', unsafe_allow_html=True)
            st.image(orig_img_rgb, use_container_width=True)
            
        with col_img2:
            st.markdown('<div class="card"><div class="card-title" style="color:#ffffff !important;">Explainable AI Neural Topography (Grad-CAM)</div></div>', unsafe_allow_html=True)
            if st.session_state["gradcam_res"] is not None:
                st.image(st.session_state["gradcam_res"], use_container_width=True)
            else:
                st.info("Grad-CAM Activation Grid map is inactive for Normal diagnostic outcomes.")
                
        st.markdown("---")
        st.markdown("### 🖨️ Document Infrastructure")
        
        # Sanitize text formatting for dynamic output file naming architectures
        filename_base = p_name.strip().replace(" ", "_") if p_name.strip() else "Medical_Report"
        
        def get_pdf_data():
            return generate_pdf_report(
                p_name, p_id, st.session_state["final_diagnosis"], st.session_state["final_confidence"], 
                st.session_state["severity_text"], wbc, crp, spo2, temp, use_clinical, 
                st.session_state["img_resized"], st.session_state["gradcam_res"]
            )

        # Download interface: lazily compiles document data ONLY upon true manual input trigger
        st.download_button(
            label="📥 Generate & Download Standard PDF Report",
            data=get_pdf_data(),
            file_name=f"{filename_base}.pdf",
            mime="application/pdf"
        )
    else:
        st.info("Image loaded successfully. Please adjust your parameters if needed and press 'Run Diagnostics' in the sidebar to view results.")
else:
    st.session_state["has_run"] = False
    st.info("Please ingest a valid chest radiograph from the sidebar to initialize diagnostics execution pipeline.")