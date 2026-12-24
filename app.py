import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kanker Payudara (End-to-End ML)",
    layout="wide",
)

st.title("End-to-End ML Deployment: Breast Cancer Classification")
st.caption("Pipeline terserialisasi (Preprocessing + Model terbaik hasil GridSearchCV)")

BASE_DIR = Path(__file__).resolve().parent

candidate_bundles = [
    BASE_DIR / "artifacts" / "model_pipeline.joblib",
    BASE_DIR.parent / "artifacts" / "model_pipeline.joblib",
]
bundle_path = next((p for p in candidate_bundles if p.exists()), None)

if bundle_path is None:
    st.error(
        "File `model_pipeline.joblib` tidak ditemukan. Pastikan berada di "
        "`artifacts/model_pipeline.joblib` di sebelah `app.py`."
    )
    st.stop()

bundle = joblib.load(bundle_path)
pipeline = bundle["pipeline"]
feature_names = bundle["feature_names"]
target_names = bundle["target_names"]

st.info(f"Model aktif: **{bundle.get('model_name', 'Pipeline ML')}**")

# Tampilkan metrik jika metrics.json tersedia
candidate_metrics = [
    bundle_path.parent / "metrics.json",
    BASE_DIR / "artifacts" / "metrics.json",
]
metrics_path = next((p for p in candidate_metrics if p.exists()), None)
if metrics_path is not None:
    with open(metrics_path, encoding="utf-8") as f:
        metrics_data = json.load(f)
    if "results" in metrics_data:
        with st.expander("Ringkasan Komparasi Model (dari metrics.json)"):
            st.dataframe(pd.DataFrame(metrics_data["results"]), use_container_width=True)

st.subheader("Input Fitur Prediksi")
preset = st.radio(
    "Pilih preset nilai awal (rata-rata kelas):",
    ["Benign (Jinak)", "Malignant (Ganas)"],
    horizontal=True,
)

sample_benign = bundle.get("sample_benign", {})
sample_malignant = bundle.get("sample_malignant", {})
base_values = sample_benign if "Benign" in preset else sample_malignant

inputs = {}
cols = st.columns(3)
for idx, feat in enumerate(feature_names):
    with cols[idx % 3]:
        default_val = float(base_values.get(feat, 0.0))
        inputs[feat] = st.number_input(
            feat,
            value=round(default_val, 4),
            format="%.4f",
            key=f"feat_{idx}",
        )

if st.button("Prediksi", type="primary"):
    df_input = pd.DataFrame([inputs], columns=feature_names)
    pred = int(pipeline.predict(df_input)[0])

    st.divider()
    st.subheader(f"Hasil Prediksi: `{target_names[pred].upper()}`")

    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(df_input)[0]
        c1, c2 = st.columns(2)
        c1.metric(f"Probabilitas {target_names[0]}", f"{proba[0]:.2%}")
        c2.metric(f"Probabilitas {target_names[1]}", f"{proba[1]:.2%}")

# Tampilkan grafik evaluasi jika tersedia
candidate_reports = [
    BASE_DIR / "reports",
    BASE_DIR.parent / "reports",
]
reports_dir = next((p for p in candidate_reports if p.exists()), None)
if reports_dir is not None:
    comp_img = reports_dir / "model_comparison.png"
    cm_img = reports_dir / "confusion_matrix.png"
    if comp_img.exists() or cm_img.exists():
        st.divider()
        st.subheader("Visualisasi Evaluasi Model")
        r1, r2 = st.columns(2)
        if comp_img.exists():
            r1.image(str(comp_img), caption="Perbandingan Performa Model")
        if cm_img.exists():
            r2.image(str(cm_img), caption="Confusion Matrix Model Terbaik")