
import json
from pathlib import Path

import gdown
import joblib
import pandas as pd
import streamlit as st


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE_ID = "1RUCtcyVuD04Ab8mJslAsChzeCUr8fer3"

MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

FEATURES = [
    "Frequency",
    "Angle_of_Attack",
    "Chord_Length",
    "Free_stream_velocity",
    "Suction_side_displacement_thickness"
]

FEATURE_CONFIG = {
    "Frequency": {
        "label": "Frequency",
        "unit": "Hz",
        "min": 200.0,
        "max": 20000.0,
        "default": 1000.0,
        "step": 100.0
    },
    "Angle_of_Attack": {
        "label": "Angle of Attack",
        "unit": "Degrees",
        "min": 0.0,
        "max": 25.0,
        "default": 5.0,
        "step": 0.5
    },
    "Chord_Length": {
        "label": "Chord Length",
        "unit": "m",
        "min": 0.01,
        "max": 0.30,
        "default": 0.1524,
        "step": 0.001
    },
    "Free_stream_velocity": {
        "label": "Free-stream Velocity",
        "unit": "m/s",
        "min": 20.0,
        "max": 70.0,
        "default": 39.6,
        "step": 0.1
    },
    "Suction_side_displacement_thickness": {
        "label": "Suction-side Displacement Thickness",
        "unit": "m",
        "min": 0.0001,
        "max": 0.02,
        "default": 0.005,
        "step": 0.0001
    }
}


# =====================================================
# 2. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="AeroSound | Prediction System",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #071426,
        #102b43,
        #071426
    );
    color: white;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(
        120deg,
        #123c5a,
        #087f8c
    );
    padding: 45px;
    border-radius: 24px;
    margin-bottom: 30px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
}

.hero h1 {
    font-size: 55px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.hero h3 {
    color: #d9f4ff;
    font-weight: 500;
}

.hero p {
    color: #e4f5fa;
    font-size: 18px;
    line-height: 1.7;
}

.section {
    background: rgba(255,255,255,0.06);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.1);
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.07);
    padding: 20px;
    border-radius: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #087f8c, #13a89e);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #13a89e;
    color: white;
    border: none;
}

.result-box {
    background: linear-gradient(
        120deg,
        #087f8c,
        #075b70
    );
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin-top: 20px;
    color: white;
}

.result-number {
    font-size: 48px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #91a8bb;
    padding: 25px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <h1>🔊 AeroSound</h1>

    <h3>Airfoil Self-Noise Prediction System</h3>

    <p>
    Aplikasi Machine Learning untuk memperkirakan
    <b>Scaled Sound Pressure Level</b> berdasarkan
    lima parameter aerodinamika pada Airfoil Self-Noise Dataset.
    </p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 5. DOWNLOAD MODEL DARI GOOGLE DRIVE
# =====================================================

def download_model():

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024:
        return

    url = (
        "https://drive.google.com/uc?id="
        + MODEL_FILE_ID
    )

    result = gdown.download(
        url=url,
        output=str(MODEL_PATH),
        quiet=False
    )

    if (
        result is None
        or not MODEL_PATH.exists()
        or MODEL_PATH.stat().st_size <= 1024
    ):
        raise RuntimeError(
            "Model gagal diunduh. Pastikan Google Drive "
            "diatur menjadi Anyone with the link - Viewer."
        )


# =====================================================
# 6. LOAD METADATA
# =====================================================

def load_metadata():

    if not METADATA_PATH.exists():

        return {
            "model_name": "RandomForestRegressor",
            "features": FEATURES,
            "target": "Scaled Sound Pressure Level",
            "dataset": "Airfoil Self-Noise Dataset",
            "metrics": {}
        }

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return metadata


# =====================================================
# 7. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    download_model()

    model = joblib.load(MODEL_PATH)

    metadata = load_metadata()

    return model, metadata


try:

    with st.spinner(
        "Sedang mengunduh dan memuat model Machine Learning..."
    ):

        model, metadata = load_model()

    st.success("Model Machine Learning berhasil dimuat!")

except Exception as error:

    st.error(
        f"Gagal memuat model: {error}"
    )

    st.info(
        "Pastikan Google Drive dapat diakses dan versi "
        "scikit-learn serta NumPy sesuai dengan lingkungan "
        "saat model dilatih."
    )

    st.stop()


# =====================================================
# 8. VALIDASI FITUR
# =====================================================

features = metadata.get("features", FEATURES)

if (
    not isinstance(features, list)
    or not features
    or any(feature not in FEATURE_CONFIG for feature in features)
):

    st.error(
        "Daftar fitur dalam metadata.json tidak sesuai."
    )

    st.stop()


# =====================================================
# 9. INFORMASI MODEL
# =====================================================

st.markdown("## 📊 Informasi Model")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Algoritma",
        metadata.get(
            "model_name",
            type(model).__name__
        )
    )

with col2:

    st.metric(
        "Jumlah Fitur",
        len(features)
    )

with col3:

    st.metric(
        "Dataset",
        "Airfoil Self-Noise"
    )


st.divider()


# =====================================================
# 10. INPUT PARAMETER
# =====================================================

st.markdown("## 🧪 Input Parameter Airfoil")

st.write(
    "Masukkan lima parameter aerodinamika berikut "
    "untuk mendapatkan hasil prediksi tingkat kebisingan."
)

with st.form("airfoil_form"):

    col1, col2 = st.columns(2)

    input_values = {}

    for index, feature in enumerate(features):

        config = FEATURE_CONFIG[feature]

        target_col = col1 if index % 2 == 0 else col2

        with target_col:

            input_values[feature] = st.number_input(
                label=f"{config['label']} ({config['unit']})",
                min_value=float(config["min"]),
                max_value=float(config["max"]),
                value=float(config["default"]),
                step=float(config["step"]),
                help=f"Masukkan nilai {config['label']}."
            )

    submitted = st.form_submit_button(
        "🔍 PREDIKSI TINGKAT KEBISINGAN",
        use_container_width=True,
        type="primary"
    )


# =====================================================
# 11. PROSES PREDIKSI
# =====================================================

if submitted:

    try:

        input_data = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        st.markdown(
            f"""
            <div class="result-box">

                <h3>HASIL PREDIKSI</h3>

                <div class="result-number">
                    {prediction:.3f} dB
                </div>

                <p>
                    Estimated Scaled Sound Pressure Level
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )

        st.success(
            "Prediksi berhasil dilakukan!"
        )

        st.markdown("### Detail Parameter")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Hasil merupakan estimasi model Machine Learning, "
            "bukan hasil pengukuran langsung."
        )

    except Exception as error:

        st.error(
            f"Prediksi gagal dilakukan: {error}"
        )


# =====================================================
# 12. METRIK EVALUASI
# =====================================================

st.divider()

st.markdown("## 📈 Evaluasi Model")

metrics = metadata.get("metrics", {})

if isinstance(metrics, dict) and metrics:

    metric_columns = st.columns(len(metrics))

    for column, (name, value) in zip(
        metric_columns,
        metrics.items()
    ):

        with column:

            try:

                st.metric(
                    name,
                    f"{float(value):.4f}"
                )

            except (ValueError, TypeError):

                st.metric(
                    name,
                    str(value)
                )

else:

    st.info(
        "Metrik evaluasi belum tersedia di metadata.json."
    )


# =====================================================
# 13. INFORMASI TAMBAHAN
# =====================================================

with st.expander("ℹ️ Tentang AeroSound"):

    st.write("""
    AeroSound merupakan aplikasi prediksi tingkat kebisingan
    airfoil menggunakan pendekatan Machine Learning.

    Sistem menggunakan lima parameter:

    1. Frequency
    2. Angle of Attack
    3. Chord Length
    4. Free-stream Velocity
    5. Suction-side Displacement Thickness

    Target prediksi adalah Scaled Sound Pressure Level.
    """)

    st.write(
        "Nama model:",
        metadata.get(
            "model_name",
            type(model).__name__
        )
    )

    st.write(
        "Dataset:",
        metadata.get(
            "dataset",
            "Airfoil Self-Noise Dataset"
        )
    )


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown("""
<div class="footer">

    <hr>

    <b>AeroSound</b><br>

    Airfoil Self-Noise Prediction System<br>

    Machine Learning Project

</div>
""", unsafe_allow_html=True)
