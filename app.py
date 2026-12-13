import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "airfoil_best_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

st.set_page_config(
    page_title="Airfoil Self-Noise Prediction",
    page_icon="🔊",
    layout="centered",
)

FEATURE_CONFIG = {
    "Frequency": {
        "label": "Frequency (Hz)",
        "default": 1000.0,
        "min": 200.0,
        "max": 20000.0,
        "step": 100.0,
        "help": "Frekuensi pengukuran dalam Hz.",
    },
    "Angle_of_Attack": {
        "label": "Angle of Attack (degrees)",
        "default": 5.0,
        "min": 0.0,
        "max": 25.0,
        "step": 0.5,
        "help": "Sudut serang airfoil dalam derajat.",
    },
    "Chord_Length": {
        "label": "Chord Length (m)",
        "default": 0.1524,
        "min": 0.01,
        "max": 0.30,
        "step": 0.001,
        "help": "Panjang chord airfoil dalam meter.",
    },
    "Free_stream_velocity": {
        "label": "Free-stream Velocity (m/s)",
        "default": 39.6,
        "min": 20.0,
        "max": 70.0,
        "step": 0.1,
        "help": "Kecepatan aliran bebas dalam m/s.",
    },
    "Suction_side_displacement_thickness": {
        "label": "Suction-side Displacement Thickness (m)",
        "default": 0.005,
        "min": 0.0001,
        "max": 0.02,
        "step": 0.0001,
        "help": "Ketebalan displacement sisi hisap dalam meter.",
    },
}


@st.cache_resource
def load_model_and_metadata(model_file: str, metadata_file: str):
    model = joblib.load(model_file)
    with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    return model, metadata


st.title("🔊 Airfoil Self-Noise Prediction")
st.write(
    "Aplikasi ini memperkirakan **Scaled Sound Pressure Level** berdasarkan "
    "lima parameter aerodinamika pada Airfoil Self-Noise Dataset."
)
st.info(
    "Masukkan parameter airfoil, lalu tekan tombol prediksi untuk memperoleh "
    "estimasi tingkat tekanan suara."
)

if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
    st.error(
        "File model atau metadata belum ditemukan. Pastikan struktur repository "
        "berisi folder `artifacts` dengan `airfoil_best_model.joblib` dan `metadata.json`."
    )
    st.stop()

try:
    model, metadata = load_model_and_metadata(str(MODEL_PATH), str(METADATA_PATH))
except json.JSONDecodeError:
    st.error(
        "Isi metadata.json bukan JSON yang valid. Buat ulang metadata.json dari "
        "cell penyimpanan artifacts di Google Colab; jangan isi dengan kode Python."
    )
    st.stop()
except Exception as error:
    st.error(f"Gagal memuat model atau metadata: {error}")
    st.stop()

features = metadata.get("features", [])
if not features:
    st.error("Daftar fitur tidak ditemukan di metadata.json.")
    st.stop()

unknown_features = [feature for feature in features if feature not in FEATURE_CONFIG]
if unknown_features:
    st.error(f"Fitur berikut belum dikonfigurasi di aplikasi: {unknown_features}")
    st.stop()

st.subheader("Parameter input airfoil")
with st.form("airfoil_prediction_form"):
    input_values = {}
    for feature in features:
        config = FEATURE_CONFIG[feature]
        input_values[feature] = st.number_input(
            config["label"],
            min_value=float(config["min"]),
            max_value=float(config["max"]),
            value=float(config["default"]),
            step=float(config["step"]),
            help=config["help"],
            key=feature,
        )
    submitted = st.form_submit_button("Prediksi tingkat kebisingan", type="primary")

if submitted:
    try:
        input_frame = pd.DataFrame([input_values], columns=features)
        prediction = float(model.predict(input_frame)[0])
        st.success(f"Prediksi Scaled Sound Pressure Level: **{prediction:.3f} dB**")
        st.caption("Hasil merupakan estimasi model Machine Learning, bukan pengukuran langsung.")
    except Exception as error:
        st.error(f"Prediksi gagal dilakukan: {error}")

with st.expander("Informasi model"):
    st.write("Model:", metadata.get("model_name", "Tidak tersedia"))
    metrics = metadata.get("metrics", {})
    if metrics:
        st.write("Metrik evaluasi pada data testing:")
        st.json(metrics)

st.caption("Proyek pembelajaran Machine Learning — Airfoil Self-Noise Dataset.")
