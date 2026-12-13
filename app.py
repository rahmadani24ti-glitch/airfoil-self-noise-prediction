
import os
import json
import joblib
import gdown
import streamlit as st
import pandas as pd

# =========================
# CONFIGURATION
# =========================
st.set_page_config(
    page_title="AeroSound | Airfoil Noise Prediction",
    page_icon="✈️",
    layout="wide"
)

MODEL_FILE_ID = "1kc30jhb6tuh85E2my88LZUTWHxFdrnE4"
MODEL_PATH = "model.joblib"
METADATA_PATH = "metadata.json"

FEATURES = [
    "Frequency",
    "Angle_of_Attack",
    "Chord_Length",
    "Free_stream_velocity",
    "Suction_side_displacement_thickness"
]

# =========================
# STYLE
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #102b46);
    color: #ffffff;
}
.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}
h1, h2, h3, p, label {
    color: #ffffff !important;
}
.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(110deg, #12395b, #087e8b);
    margin-bottom: 25px;
}
.metric-card {
    background: #163653;
    border: 1px solid #285477;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}
.result {
    background: #0c5965;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}
div.stButton > button {
    background: #12b8c5;
    color: #062033;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
    padding: 12px;
}
div.stButton > button:hover {
    background: #55dce1;
    color: #062033;
}
</style>
""", unsafe_allow_html=True)

# =========================
# DOWNLOAD MODEL
# =========================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={MODEL_FILE_ID}"
        result = gdown.download(
            url,
            MODEL_PATH,
            quiet=False,
            fuzzy=True
        )

        if result is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "Model gagal diunduh. Periksa akses Google Drive."
            )

    if os.path.getsize(MODEL_PATH) < 1000:
        raise RuntimeError("File model tidak valid atau terlalu kecil.")

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# =========================
# HEADER
# =========================
st.markdown("""
<div class="hero">
    <h1>✈️ AeroSound</h1>
    <h3>Airfoil Self-Noise Prediction System</h3>
    <p>
        Machine learning application to predict scaled sound pressure
        level based on aerodynamic parameters.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
try:
    model = load_model()
    metadata = load_metadata()
    st.success("Model berhasil dimuat.")
except Exception as e:
    st.error(f"Model tidak dapat dimuat: {e}")
    st.info(
        "Pastikan file model di Google Drive sudah dibagikan "
        "dengan akses Anyone with the link."
    )
    st.stop()

# =========================
# MODEL INFORMATION
# =========================
st.subheader("Model Information")

model_name = metadata.get(
    "model_name",
    type(model).__name__
)

st.markdown(
    f"""
    <div class="metric-card">
        <h3>{model_name}</h3>
        <p>Prediction Model</p>
    </div>
    """,
    unsafe_allow_html=True
)

metrics = metadata.get("metrics", {})

c1, c2, c3 = st.columns(3)

for col, label, key in [
    (c1, "MAE", "MAE"),
    (c2, "RMSE", "RMSE"),
    (c3, "R² Score", "R2")
]:
    value = metrics.get(key)
    with col:
        display = f"{value:.4f}" if isinstance(value, (int, float)) else "Belum tersedia"
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>{label}</h3>
                <h2>{display}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

st.divider()

# =========================
# INPUT FORM
# =========================
st.subheader("Enter Aerodynamic Parameters")
st.write("Masukkan lima parameter berikut untuk mendapatkan hasil prediksi.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        frequency = st.number_input(
            "Frequency (Hz)",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

        angle = st.number_input(
            "Angle of Attack (degrees)",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

        chord = st.number_input(
            "Chord Length (m)",
            min_value=0.0,
            value=0.1,
            step=0.01,
            format="%.4f"
        )

    with col2:
        velocity = st.number_input(
            "Free Stream Velocity (m/s)",
            min_value=0.0,
            value=50.0,
            step=1.0
        )

        thickness = st.number_input(
            "Suction Side Displacement Thickness (m)",
            min_value=0.0,
            value=0.001,
            step=0.0001,
            format="%.5f"
        )

    submitted = st.form_submit_button("Predict Sound Pressure Level")

# =========================
# PREDICTION
# =========================
if submitted:
    if frequency <= 0 or chord <= 0 or velocity <= 0:
        st.warning(
            "Frequency, chord length, dan velocity harus lebih besar dari 0."
        )
    else:
        input_data = pd.DataFrame(
            [[frequency, angle, chord, velocity, thickness]],
            columns=FEATURES
        )

        try:
            prediction = model.predict(input_data)[0]

            st.markdown(
                f"""
                <div class="result">
                    <h3>Prediction Result</h3>
                    <h1>{prediction:.4f} dB</h1>
                    <p>Predicted Scaled Sound Pressure Level</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.subheader("Input Summary")
            st.dataframe(input_data, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# =========================
# FOOTER
# =========================
st.divider()
st.caption(
    "AeroSound | Airfoil Self-Noise Prediction | Machine Learning Project"
)
