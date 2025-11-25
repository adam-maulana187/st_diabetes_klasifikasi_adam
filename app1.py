# app.py
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Konfigurasi Halaman & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction - Random Forest",
    layout="wide"
)

# Sedikit CSS agar tampilan lebih seperti dashboard
st.markdown(
    """
    <style>
    .main {
        background-color: #f5f7fb;
    }

    .app-header {
        background: linear-gradient(90deg, #1f4e79 0%, #2f7ed8 50%, #41b3e0 100%);
        padding: 18px 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 20px;
    }
    .app-header h1 {
        font-size: 1.8rem;
        margin-bottom: 4px;
    }
    .app-header p {
        font-size: 0.95rem;
        margin-bottom: 0;
        opacity: 0.9;
    }

    .metric-card {
        background: #ffffff;
        padding: 18px 20px 14px 20px;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border: 1px solid #e6e9f2;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #6b7280;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1f4e79;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 10px;
        margin-bottom: 5px;
        color: #111827;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Header cantik
st.markdown(
    """
    <div class="app-header">
        <h1>Diabetes Prediction Dashboard</h1>
        <p>Klasifikasi diabetes dengan algoritma Random Forest pada dataset medis.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Dataset9_Diabetes_Prediction.csv")
    return df

data = load_data()

# ---------------------------------------------------------
# 3. Persiapan Fitur dan Target
# ---------------------------------------------------------
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ---------------------------------------------------------
# 4. Sidebar - Pengaturan Model dan Input Pasien
# ---------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan Model")

test_size = st.sidebar.slider(
    "Proporsi Data Uji (test_size)",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05
)

random_state = st.sidebar.number_input(
    "Random State",
    min_value=0,
    max_value=999,
    value=42,
    step=1
)

n_estimators = st.sidebar.slider(
    "Jumlah Pohon (n_estimators)",
    min_value=50,
    max_value=500,
    value=150,
    step=50
)

max_depth = st.sidebar.slider(
    "Kedalaman Maksimum Pohon (max_depth)",
    min_value=2,
    max_value=20,
    value=8,
    step=1
)

st.sidebar.markdown("---")
train_button = st.sidebar.button("🚀 Latih Model")

st.sidebar.markdown("---")
st.sidebar.subheader("🧍 Input Fitur Pasien Baru")

pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.sidebar.number_input("Glucose", min_value=0, max_value=300, value=120)
blood_pressure = st.sidebar.number_input("BloodPressure", min_value=0, max_value=200, value=70)
skin_thickness = st.sidebar.number_input("SkinThickness", min_value=0, max_value=100, value=20)
insulin = st.sidebar.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
dpf = st.sidebar.number_input("DiabetesPedigreeFunction", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=35)

predict_button = st.sidebar.button("📌 Prediksi Pasien Baru")

# ---------------------------------------------------------
# 5. Fungsi Training dan Evaluasi
# ---------------------------------------------------------
def train_model(X, y, test_size, random_state, n_estimators, max_depth):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Definisi model Random Forest
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )

    # Training
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi
    acc = accuracy_score(y_test, y_pred)
    cls_report_txt = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred)

    return model, X_train, X_test, y_train, y_test, y_pred, acc, cls_report_txt, cm

# ---------------------------------------------------------
# 6. Tabs Utama (Overview, Model, Prediksi)
# ---------------------------------------------------------
tab_overview, tab_model, tab_predict = st.tabs(
    ["🔍 Data Overview", "📊 Model & Evaluasi", "🧪 Prediksi Interaktif"]
)

# STATE sederhana untuk model
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "model_obj" not in st.session_state:
    st.session_state.model_obj = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "cm" not in st.session_state:
    st.session_state.cm = None
if "cls_report_txt" not in st.session_state:
    st.session_state.cls_report_txt = None

# ---------------------------------------------------------
# TAB 1 – DATA OVERVIEW
# ---------------------------------------------------------
with tab_overview:
    st.markdown('<div class="section-title">Gambaran Umum Dataset</div>', unsafe_allow_html=True)
    colA, colB = st.columns([1.8, 1.2])

    with colA:
        st.write(f"Jumlah baris: **{data.shape[0]}**, jumlah kolom: **{data.shape[1]}**")
        st.dataframe(data.head(), use_container_width=True)

    with colB:
        st.markdown("**Distribusi Kelas Outcome**")
        outcome_counts = data["Outcome"].value_counts().sort_index()
        labels = ["Tidak Diabetes (0)", "Diabetes (1)"]

        fig, ax = plt.subplots()
        ax.bar(labels, outcome_counts.values)
        ax.set_ylabel("Jumlah")
        ax.set_title("Distribusi Outcome")
        st.pyplot(fig, use_container_width=True)

    with st.expander("Lihat statistik deskriptif"):
        st.dataframe(data.describe(), use_container_width=True)

    st.markdown('<div class="section-title">Fitur dan Target</div>', unsafe_allow_html=True)
    st.write("**Fitur (X):**", list(X.columns))
    st.write("**Target (y):** `Outcome` (0 = Tidak Diabetes, 1 = Diabetes)")

# ---------------------------------------------------------
# JALANKAN TRAINING KETIKA TOMBOL DIKLIK
# ---------------------------------------------------------
if train_button:
    model, X_train, X_test, y_train, y_test, y_pred, acc, cls_report_txt, cm = train_model(
        X, y, test_size, random_state, n_estimators, max_depth
    )

    st.session_state.model_trained = True
    st.session_state.model_obj = model
    st.session_state.metrics = {"accuracy": acc}
    st.session_state.cm = cm
    st.session_state.cls_report_txt = cls_report_txt

# ---------------------------------------------------------
# TAB 2 – MODEL & EVALUASI
# ---------------------------------------------------------
with tab_model:
    if not st.session_state.model_trained:
        st.info("Silakan atur parameter di sidebar, lalu klik **🚀 Latih Model** untuk melihat hasil evaluasi.")
    else:
        acc = st.session_state.metrics["accuracy"]
        cm = st.session_state.cm
        cls_report_txt = st.session_state.cls_report_txt

        # Kartu metrik
        st.markdown('<div class="section-title">Ringkasan Performa Model</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-title">Accuracy (Data Uji)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{acc*100:.2f}%</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-title">Jumlah Data</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{len(data)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-title">Jumlah Fitur</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{X.shape[1]}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Confusion Matrix & Classification Report</div>', unsafe_allow_html=True)
        col_cm, col_rep = st.columns([1.3, 1])

        with col_cm:
            st.markdown("**Confusion Matrix**")
            fig, ax = plt.subplots()
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(ax=ax)
            ax.set_title("Confusion Matrix")
            st.pyplot(fig, use_container_width=True)

        with col_rep:
            st.markdown("**Classification Report**")
            st.text(cls_report_txt)

# ---------------------------------------------------------
# TAB 3 – PREDIKSI INTERAKTIF
# ---------------------------------------------------------
with tab_predict:
    st.markdown('<div class="section-title">Prediksi Interaktif Pasien Baru</div>', unsafe_allow_html=True)
    st.write(
        "Isi nilai fitur pasien pada **sidebar** kemudian tekan tombol "
        "**📌 Prediksi Pasien Baru**."
    )

    if predict_button:
        if not st.session_state.model_trained:
            st.warning("Model belum dilatih. Silakan latih model terlebih dahulu di sidebar (🚀 Latih Model).")
        else:
            model = st.session_state.model_obj

            # Susun data input menjadi DataFrame 1 baris
            input_data = pd.DataFrame({
                "Pregnancies": [pregnancies],
                "Glucose": [glucose],
                "BloodPressure": [blood_pressure],
                "SkinThickness": [skin_thickness],
                "Insulin": [insulin],
                "BMI": [bmi],
                "DiabetesPedigreeFunction": [dpf],
                "Age": [age]
            })

            prediction = model.predict(input_data)[0]
            proba_all = model.predict_proba(input_data)[0]
            proba = proba_all[prediction]

            if prediction == 1:
                hasil = "Model memprediksi: **DIAGNOSIS DIABETES (1)**"
                icon = "⚠️"
            else:
                hasil = "Model memprediksi: **TIDAK DIABETES (0)**"
                icon = "✅"

            st.markdown("---")
            st.subheader("Hasil Prediksi")
            st.markdown(f"{icon} {hasil}")
            st.write(f"Probabilitas kelas tersebut: **{proba*100:.2f}%**")

            # Tampilkan probabilitas kedua kelas dalam tabel + grafik
            prob_df = pd.DataFrame(
                {
                    "Kelas": ["Tidak Diabetes (0)", "Diabetes (1)"],
                    "Probabilitas": proba_all
                }
            )

            colP1, colP2 = st.columns([1.2, 1])
            with colP1:
                st.markdown("**Probabilitas Tiap Kelas**")
                st.dataframe(prob_df, use_container_width=True)

            with colP2:
                fig_prob, ax_prob = plt.subplots()
                ax_prob.bar(prob_df["Kelas"], prob_df["Probabilitas"])
                ax_prob.set_ylim(0, 1)
                ax_prob.set_title("Probabilitas Prediksi")
                st.pyplot(fig_prob, use_container_width=True)
    else:
        st.info("Silakan isi fitur di sidebar, lalu tekan tombol **📌 Prediksi Pasien Baru**.")
