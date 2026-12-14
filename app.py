import base64
import html
import json
from pathlib import Path

import altair as alt
import gdown
import joblib
import numpy as np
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
    "Suction_side_displacement_thickness",
]


def field(label, unit, low, high, default, step, fmt, help_text):
    return {
        "label": label, "unit": unit, "min": low, "max": high,
        "default": default, "step": step, "format": fmt, "help": help_text,
    }


FEATURE_CONFIG = {
    "Frequency": field(
        "Frequency", "Hz", 200.0, 20000.0, 1000.0, 100.0, "%.0f",
        "Frekuensi suara yang dianalisis."),
    "Angle_of_Attack": field(
        "Angle of attack", "°", 0.0, 25.0, 5.0, 0.5, "%.1f",
        "Sudut antara garis chord dan arah aliran udara."),
    "Chord_Length": field(
        "Chord length", "m", 0.01, 0.30, 0.1524, 0.001, "%.4f",
        "Panjang airfoil dari tepi depan ke tepi belakang."),
    "Free_stream_velocity": field(
        "Free-stream velocity", "m/s", 20.0, 70.0, 39.6, 0.1, "%.1f",
        "Kecepatan aliran udara bebas."),
    "Suction_side_displacement_thickness": field(
        "Displacement thickness (suction side)", "m",
        0.0001, 0.02, 0.005, 0.0001, "%.4f",
        "Ketebalan perpindahan lapisan batas di sisi hisap."),
}

# =====================================================
# 2. HALAMAN DAN GAYA
# =====================================================
st.set_page_config(
    page_title="AeroSound | Prediksi Kebisingan Airfoil",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
.stApp input, .stApp button { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { max-width: 1120px; padding-top: 3.5rem; }
.hero { background: #0B2540; border-radius: 14px; padding: 32px 36px;
  margin-bottom: 20px; border-bottom: 4px solid #2BB3C0; }
.stApp .hero h1 { color: #FFFFFF; font-size: 2.3rem; margin: 0; padding: 0; }
.stApp .hero p { color: #C9DAEA; margin: 8px 0 0; max-width: 62ch; }
div[data-testid="stForm"], div[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #D8E0E9; border-radius: 12px; }
div[data-testid="stMetric"] { padding: 16px 20px; }
div[data-testid="stFormSubmitButton"],
div[data-testid="stFormSubmitButton"] button { width: 100%; }
.panel { background: #FFFFFF; border: 1px solid #D8E0E9;
  border-radius: 12px; padding: 24px; text-align: center; }
.panel img { width: 100%; max-width: 380px; }
.value { font-size: 3.4rem; font-weight: 700; color: #0B2540; line-height: 1.2; }
.value span { font-size: 1.3rem; color: #5B6B7F; margin-left: 6px; }
.muted { color: #5B6B7F; font-size: 0.92rem; }
.footer { text-align: center; color: #5B6B7F; font-size: 0.85rem;
  border-top: 1px solid #D8E0E9; margin-top: 40px; padding-top: 16px; }
.stApp, header[data-testid="stHeader"] { background: #FFFFFF; }
.stApp, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp table, .stApp th, .stApp td,
div[data-testid="stMetric"] * { color: #111827; }
.stApp input, .stApp div[data-baseweb="input"],
.stApp div[data-baseweb="base-input"], .stApp input + div,
div[data-testid="stNumberInput"] button {
  background: #F3F4F6; color: #111827; -webkit-text-fill-color: #111827; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #075985; }
div[data-testid="stFormSubmitButton"] button {
  background: #075985; border: none; min-height: 46px; }
.stApp div[data-testid="stFormSubmitButton"] button p {
  color: #FFFFFF; font-weight: 600; }
.stApp .hero p { color: #FFFFFF; }
.stApp .muted, .stApp .value span, .stApp .footer { color: #374151; }
.stApp, header[data-testid="stHeader"] { background: #F1F5F9; }
.hero { background: linear-gradient(115deg, #0B2540, #075985);
  padding: 40px 44px; border-radius: 20px; border-bottom: none;
  box-shadow: 0 14px 30px rgba(11,37,64,.22); }
.stApp .hero h1 { font-size: 2.8rem; letter-spacing: -.02em; }
div[data-testid="stForm"] { padding: 26px; border-radius: 18px;
  box-shadow: 0 6px 20px rgba(15,23,42,.06); }
.stApp div[data-baseweb="tab-list"] { gap: 28px; }
.stApp button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; }
.stApp .panel { background: #0B2540; border: none; border-radius: 18px;
  padding: 32px 24px; box-shadow: 0 14px 30px rgba(11,37,64,.22); }
.stApp .panel .muted { color: #D6E4F0; }
.stApp .panel .value { color: #FFFFFF; font-size: 4rem; margin: 6px 0 10px; }
.stApp .panel .value span { color: #7DD3E0; }
div[data-testid="stFormSubmitButton"] button { border-radius: 10px;
  min-height: 52px; margin-top: 8px; }
div[data-testid="stFormSubmitButton"] button:hover { background: #0B2540; }
@media (max-width: 640px) { .hero { padding: 28px 24px; }
  .stApp .panel .value { font-size: 3rem; } }
.hero { display: flex; align-items: center; justify-content: space-between;
  gap: 24px; }
.hero img { width: 42%; max-width: 380px; }
.scale { position: relative; height: 10px; border-radius: 6px; margin: 18px 0 8px;
  background: linear-gradient(90deg, #2BB3C0, #FACC15, #F97316); }
.scale i { position: absolute; top: -5px; width: 6px; height: 20px;
  margin-left: -3px; background: #FFFFFF; border-radius: 3px; }
.ends { display: flex; justify-content: space-between; color: #D6E4F0;
  font-size: .8rem; margin-bottom: 14px; }
@media (max-width: 640px) { .hero img { display: none; } }
</style>
""", unsafe_allow_html=True)


def airfoil_image(angle):
    """Sketsa ilustratif airfoil yang miring sesuai angle of attack."""
    flow = "".join(
        f'<path d="M10 {y} H390" stroke="#4A7A9B" stroke-width="1.5" '
        'stroke-dasharray="10 8" fill="none"/>'
        for y in (25, 50, 130, 155)
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 180">'
        f'{flow}<g transform="rotate({angle} 200 90)">'
        '<path d="M80 90 C85 62 160 58 320 90 C200 100 90 108 80 90Z" '
        'fill="#FFFFFF"/><path d="M80 90 H320" stroke="#2BB3C0" '
        'stroke-width="1.5" stroke-dasharray="4 4"/></g></svg>'
    )
    encoded = base64.b64encode(svg.encode()).decode()
    return f'<img alt="Sketsa airfoil" src="data:image/svg+xml;base64,{encoded}">'


# =====================================================
# 3. MODEL DAN METADATA
# =====================================================
def download_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024:
        return
    result = gdown.download(
        url="https://drive.google.com/uc?id=" + MODEL_FILE_ID,
        output=str(MODEL_PATH),
        quiet=False,
    )
    if (result is None or not MODEL_PATH.exists()
            or MODEL_PATH.stat().st_size <= 1024):
        raise RuntimeError(
            "Model gagal diunduh. Pastikan Google Drive diatur menjadi "
            "Anyone with the link - Viewer."
        )


def load_metadata():
    if not METADATA_PATH.exists():
        return {
            "model_name": "RandomForestRegressor",
            "features": FEATURES,
            "target": "Scaled Sound Pressure Level",
            "dataset": "Airfoil Self-Noise Dataset",
            "metrics": {},
        }
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource(show_spinner=False)
def load_model():
    download_model()
    return joblib.load(MODEL_PATH), load_metadata()


# =====================================================
# 4. HEADER
# =====================================================
st.markdown(
    '<div class="hero"><div><h1>AeroSound</h1>'
    '<p>Perkirakan tingkat kebisingan airfoil dari lima parameter '
    'aerodinamika menggunakan Machine Learning.</p></div>'
    f'{airfoil_image(10)}</div>',
    unsafe_allow_html=True,
)

try:
    with st.spinner("Memuat model..."):
        model, metadata = load_model()
except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.info(
        "Pastikan Google Drive dapat diakses dan versi scikit-learn serta "
        "NumPy sesuai dengan lingkungan saat model dilatih."
    )
    st.stop()

features = metadata.get("features", FEATURES)
if (not isinstance(features, list) or not features
        or any(name not in FEATURE_CONFIG for name in features)):
    st.error("Daftar fitur dalam metadata.json tidak sesuai.")
    st.stop()

model_name = metadata.get("model_name", type(model).__name__)
dataset_name = metadata.get("dataset", "Airfoil Self-Noise Dataset")

tab_predict, tab_eval, tab_about = st.tabs(
    ["Prediksi", "Evaluasi model", "Tentang"]
)

# =====================================================
# 5. PREDIKSI
# =====================================================
with tab_predict:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        with st.form("airfoil_form"):
            st.subheader("Parameter airfoil")
            columns = st.columns(2)
            input_values = {}
            for index, name in enumerate(features):
                config = FEATURE_CONFIG[name]
                with columns[index % 2]:
                    input_values[name] = st.number_input(
                        f"{config['label']} ({config['unit']})",
                        min_value=config["min"],
                        max_value=config["max"],
                        value=config["default"],
                        step=config["step"],
                        format=config["format"],
                        help=config["help"],
                    )
            submitted = st.form_submit_button(
                "Prediksi kebisingan", type="primary"
            )

    with right:
        prediction = None
        input_data = pd.DataFrame([input_values], columns=features)

        if submitted:
            try:
                prediction = float(model.predict(input_data)[0])
            except Exception as error:
                st.error(f"Prediksi gagal dilakukan: {error}")

        if prediction is None:
            value = "–"
            note = "Isi parameter, lalu tekan Prediksi kebisingan."
        else:
            value = f"{prediction:.3f}"
            note = "Estimasi model, bukan hasil pengukuran langsung."

        sketch = airfoil_image(input_values.get("Angle_of_Attack", 0.0))
        scale = ""
        if prediction is not None:
            position = min(max((prediction - 103) / 38 * 100, 0), 100)
            scale = (
                f'<div class="scale"><i style="left:{position:.1f}%"></i></div>'
                '<div class="ends"><span>103 dB</span>'
                '<span>rentang dataset</span><span>141 dB</span></div>'
            )

        st.markdown(
            f'<div class="panel">{sketch}'
            '<div class="muted">Scaled Sound Pressure Level</div>'
            f'<div class="value">{value}<span>dB</span></div>'
            f'{scale}<div class="muted">{note}</div></div>',
            unsafe_allow_html=True,
        )

    if prediction is not None:
        if "Frequency" in features:
            st.markdown("#### Kebisingan pada berbagai frekuensi")
            sweep = pd.concat([input_data] * 80, ignore_index=True)
            sweep["Frequency"] = np.geomspace(200, 20000, 80)
            curve = pd.DataFrame({
                "f": sweep["Frequency"], "spl": model.predict(sweep[features])
            })
            x = alt.X("f:Q", title="Frekuensi (Hz)",
                      scale=alt.Scale(type="log", domain=[200, 20000]))
            y = alt.Y("spl:Q", title="Tingkat kebisingan (dB)",
                      scale=alt.Scale(zero=False))
            line = alt.Chart(curve).mark_line(
                color="#075985", strokeWidth=3).encode(x=x, y=y)
            point = alt.Chart(pd.DataFrame({
                "f": [input_values["Frequency"]], "spl": [prediction]
            })).mark_point(
                size=180, filled=True, color="#E8590C", opacity=1
            ).encode(x=x, y=y)
            chart = (line + point).properties(
                width="container", height=320, background="#FFFFFF",
                padding=18,
            ).configure_axis(
                labelColor="#111827", titleColor="#111827",
                gridColor="#E5E7EB", labelFontSize=12, titleFontSize=13,
            )
            st.altair_chart(chart, theme=None)
            st.caption(
                "Titik oranye adalah inputmu. Parameter lain dibuat tetap."
            )

        st.markdown("#### Parameter yang digunakan")
        table = input_data.rename(columns={
            name: f"{FEATURE_CONFIG[name]['label']} ({FEATURE_CONFIG[name]['unit']})"
            for name in features
        })
        st.table(table)

# =====================================================
# 6. EVALUASI
# =====================================================
with tab_eval:
    metrics = metadata.get("metrics", {})
    if isinstance(metrics, dict) and metrics:
        for column, (name, score) in zip(
            st.columns(len(metrics)), metrics.items()
        ):
            try:
                column.metric(name, f"{float(score):.4f}")
            except (ValueError, TypeError):
                column.metric(name, str(score))
    else:
        st.info("Metrik evaluasi belum tersedia di metadata.json.")

# =====================================================
# 7. TENTANG
# =====================================================
with tab_about:
    st.write(
        "AeroSound memprediksi tingkat kebisingan yang dihasilkan airfoil "
        "berdasarkan parameter berikut:"
    )
    st.markdown(
        "\n".join(f"- {FEATURE_CONFIG[name]['label']}" for name in features)
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Algoritma", model_name)
    col2.metric("Jumlah fitur", len(features))
    col3.metric("Dataset", "Airfoil Self-Noise")
    st.caption(f"Sumber data: {dataset_name}")

st.markdown(
    f'<div class="footer">AeroSound, proyek Machine Learning. '
    f'Model: {html.escape(str(model_name))}</div>',
    unsafe_allow_html=True,
)
