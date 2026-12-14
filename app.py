import base64
import json
from pathlib import Path

import altair as alt
import gdown
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE_ID = "1RUCtcyVuD04Ab8mJslAsChzeCUr8fer3"
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

# nama: (label, satuan, min, max, default, step, format)
CONFIG = {
    "Frequency": ("Frekuensi", "Hz", 200.0, 20000.0, 1000.0, 100.0, "%.0f"),
    "Angle_of_Attack": ("Angle of attack", "°", 0.0, 25.0, 5.0, 0.1, "%.1f"),
    "Chord_Length": ("Chord length", "m", 0.0254, 0.3048, 0.1524, 0.0001, "%.4f"),
    "Free_stream_velocity": ("Kecepatan aliran", "m/s", 20.0, 71.3, 39.6, 0.1, "%.1f"),
    "Suction_side_displacement_thickness": (
        "Displacement thickness", "m", 0.0004, 0.0585, 0.005, 0.0001, "%.4f"),
}
FEATURES = list(CONFIG)
LOW, HIGH = 103.0, 141.0  # kira-kira rentang target di dataset

st.set_page_config(page_title="AeroSound", page_icon="🔊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp input,
.stApp button { font-family: 'IBM Plex Sans', sans-serif; }
.stApp, header[data-testid="stHeader"] { background: #F1F5F9; }
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #DCE3EC; }
.stApp, .stApp p, .stApp label, .stApp h2, .stApp h3 { color: #111827; }
.block-container { max-width: 1200px; padding-top: 3.5rem; }
.hero { background: linear-gradient(115deg,#081C33,#075985); border-radius: 20px;
  padding: 28px 34px; margin-bottom: 18px; }
.stApp .hero h1 { color: #FFF; margin: 0; padding: 0; font-size: 2.4rem; }
.stApp .hero p { color: #E0F2FE; margin: 6px 0 0; }
.cards { display: grid; grid-template-columns: repeat(auto-fit,minmax(190px,1fr));
  gap: 14px; margin: 6px 0 18px; }
.card { background: #FFF; border: 1px solid #DCE3EC; border-radius: 16px;
  padding: 18px 20px; box-shadow: 0 6px 18px rgba(15,23,42,.06); }
.card small { color: #475569; font-size: .85rem; }
.card b { display: block; color: #0B2540; font-size: 1.8rem; }
.card.main { background: #0B2540; }
.card.main small { color: #BAE6FD; }
.card.main b { color: #FFF; }
.box { background: #FFF; border: 1px solid #DCE3EC; border-radius: 16px;
  padding: 12px; text-align: center; }
.box img { width: 100%; }
.stApp button[kind="primary"] { background: #075985; border: none; }
.stApp button[kind="primary"] p { color: #FFFFFF; }
</style>""", unsafe_allow_html=True)


def svg_image(body, view):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">{body}</svg>'
    data = base64.b64encode(svg.encode()).decode()
    return f'<div class="box"><img alt="" src="data:image/svg+xml;base64,{data}"></div>'


def airfoil(angle):
    flow = "".join(
        f'<path d="M10 {y}H390" stroke="#7DB7D1" stroke-dasharray="12 8"/>'
        for y in (30, 60, 160, 190))
    return svg_image(
        f'{flow}<g transform="rotate({angle} 200 110)">'
        '<path d="M70 110C76 74 170 70 330 110C200 124 82 134 70 110Z" fill="#0B2540"/>'
        '<path d="M70 110H330" stroke="#2BB3C0" stroke-dasharray="5 4"/></g>',
        "0 0 400 220")


def gauge(value):
    ratio = min(max((value - LOW) / (HIGH - LOW), 0), 1)
    arc = 'd="M50 180A150 150 0 0 1 350 180" fill="none" stroke-width="26"'
    return svg_image(
        f'<path {arc} stroke="#E2E8F0"/>'
        f'<path {arc} stroke="#0E7490" pathLength="100" '
        f'stroke-dasharray="{ratio * 100:.1f} 100"/>'
        '<g font-family="sans-serif" text-anchor="middle" fill="#0B2540">'
        f'<text x="200" y="160" font-size="52" font-weight="700">{value:.1f}</text>'
        '<text x="200" y="188" font-size="18">dB</text>'
        f'<text x="50" y="212" font-size="15">{LOW:.0f}</text>'
        f'<text x="350" y="212" font-size="15">{HIGH:.0f}</text></g>',
        "0 0 400 220")


@st.cache_resource(show_spinner=False)
def load_model():
    if not (MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024):
        gdown.download(url="https://drive.google.com/uc?id=" + MODEL_FILE_ID,
                       output=str(MODEL_PATH), quiet=False)
    if not (MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024):
        raise RuntimeError("Model gagal diunduh. Cek akses link Google Drive.")
    metadata = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return joblib.load(MODEL_PATH), metadata


try:
    with st.spinner("Memuat model..."):
        model, metadata = load_model()
except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()

features = metadata.get("features", FEATURES)
if not features or any(f not in CONFIG for f in features):
    st.error("Daftar fitur dalam metadata.json tidak sesuai.")
    st.stop()
labels = {f: f"{CONFIG[f][0]} ({CONFIG[f][1]})" for f in features}


def style(chart):
    return (chart.properties(width="container", height=340, background="#FFFFFF", padding=18)
            .configure_axis(labelColor="#111827", titleColor="#111827",
                            gridColor="#E5E7EB", labelLimit=260))


with st.sidebar:
    st.header("Parameter")
    values = {}
    for f in features:
        label, unit, low, high, default, step, fmt = CONFIG[f]
        values[f] = st.slider(labels[f], low, high, default, step, format=fmt, key=f)

    def reset():
        for f in features:
            st.session_state[f] = CONFIG[f][4]

    st.button("Kembalikan ke awal", on_click=reset)

current = pd.DataFrame([values], columns=features)
prediction = float(model.predict(current)[0])

st.markdown('<div class="hero"><h1>AeroSound</h1><p>Dashboard prediksi kebisingan '
            'airfoil. Geser parameter di samping, hasil berubah langsung.</p></div>',
            unsafe_allow_html=True)

history = st.session_state.setdefault("history", [])
delta = f"{prediction - history[-1]['Prediksi (dB)']:+.2f} dB" if history else "–"
mach = values.get("Free_stream_velocity", 0) / 340
st.markdown(
    '<div class="cards">'
    f'<div class="card main"><small>Sound pressure level</small><b>{prediction:.2f} dB</b></div>'
    f'<div class="card"><small>Selisih dari skenario tersimpan</small><b>{delta}</b></div>'
    f'<div class="card"><small>Perkiraan Mach (suara 340 m/s)</small><b>{mach:.3f}</b></div>'
    '</div>', unsafe_allow_html=True)

tab_main, tab_analysis, tab_batch, tab_model = st.tabs(
    ["Ringkasan", "Analisis parameter", "Prediksi dari CSV", "Model"])

with tab_main:
    left, right = st.columns(2)
    left.markdown(gauge(prediction), unsafe_allow_html=True)
    right.markdown(airfoil(values.get("Angle_of_Attack", 0)), unsafe_allow_html=True)
    if st.button("Simpan skenario ini", type="primary"):
        history.append({**{labels[f]: values[f] for f in features},
                        "Prediksi (dB)": round(prediction, 3)})
        st.rerun()
    if history:
        table = pd.DataFrame(history)
        st.subheader("Skenario tersimpan")
        st.dataframe(table, hide_index=True)
        st.download_button("Unduh CSV", table.to_csv(index=False),
                           "skenario.csv", "text/csv")

with tab_analysis:
    chosen = st.selectbox("Parameter yang divariasikan", features,
                          format_func=labels.get)
    low, high = CONFIG[chosen][2], CONFIG[chosen][3]
    sweep = pd.concat([current] * 80, ignore_index=True)
    sweep[chosen] = np.linspace(low, high, 80)
    if chosen == "Frequency":
        sweep[chosen] = np.geomspace(low, high, 80)
    curve = pd.DataFrame({"x": sweep[chosen], "y": model.predict(sweep)})
    x = alt.X("x:Q", title=labels[chosen], scale=alt.Scale(
        type="log" if chosen == "Frequency" else "linear", domain=[low, high]))
    y = alt.Y("y:Q", title="Prediksi (dB)", scale=alt.Scale(zero=False))
    line = alt.Chart(curve).mark_line(color="#075985", strokeWidth=3).encode(
        x=x, y=y, tooltip=["x", "y"])
    dot = alt.Chart(pd.DataFrame({"x": [values[chosen]], "y": [prediction]})
                    ).mark_point(size=200, filled=True, color="#E8590C",
                                 opacity=1).encode(x=x, y=y)
    st.altair_chart(style(line + dot), theme=None)
    best = curve.loc[curve["y"].idxmin()]
    st.info(f"Dengan parameter lain tetap, prediksi terendah {best['y']:.2f} dB "
            f"pada {labels[chosen]} = {best['x']:.4g}.")

with tab_batch:
    st.write("Unggah CSV dengan nama kolom seperti pada template.")
    st.download_button("Unduh template", current.to_csv(index=False),
                       "template.csv", "text/csv")
    upload = st.file_uploader("File CSV", type="csv")
    if upload:
        try:
            data = pd.read_csv(upload)
            data["Prediksi_dB"] = model.predict(data[features])
            st.dataframe(data, hide_index=True)
            st.download_button("Unduh hasil", data.to_csv(index=False),
                               "hasil_prediksi.csv", "text/csv")
        except Exception as error:
            st.error(f"File tidak bisa diproses: {error}. Samakan kolom dan "
                     "isinya dengan template.")

with tab_model:
    st.subheader(metadata.get("model_name", type(model).__name__))
    st.caption(metadata.get("dataset", "Airfoil Self-Noise Dataset"))
    metrics = metadata.get("metrics", {})
    if metrics:
        for column, (name, score) in zip(st.columns(len(metrics)), metrics.items()):
            column.metric(name, f"{score:.4f}" if isinstance(score, float) else str(score))
    else:
        st.info("Metrik evaluasi belum tersedia di metadata.json.")
    importance = getattr(model, "feature_importances_", None)
    if importance is not None:
        frame = pd.DataFrame({"Parameter": [labels[f] for f in features],
                              "Pengaruh": importance})
        st.subheader("Pengaruh tiap parameter pada model")
        st.altair_chart(style(alt.Chart(frame).mark_bar(color="#0E7490").encode(
            x="Pengaruh:Q", y=alt.Y("Parameter:N", sort="-x", title=None))),
            theme=None)
