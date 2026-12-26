import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

REPO_ID = "Dheeraj-2121/brain-tumor-mri"
CLASSES = ["pituitary", "meningioma", "glioma", "notumor"]

st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="centered")


@st.cache_resource
def get_model():
    path = hf_hub_download(REPO_ID, "brain_model.keras")
    return tf.keras.models.load_model(path, compile=False)


BASE_CSS = """
<style>
#MainMenu, footer, header {visibility: hidden;}
.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(255,122,0,0.22), transparent 45%),
        radial-gradient(circle at 90% 100%, rgba(255,122,0,0.12), transparent 40%),
        linear-gradient(160deg, #0b0b0d 0%, #14141a 60%, #0b0b0d 100%);
}
.block-container {padding-top: 2rem; max-width: 820px;}
.stApp, .stApp p, .stApp label, .stApp span, .stApp li {color: #e9e9ee;}
.hero {text-align: center; padding: 26px 10px 8px 10px;}
.badge {display: inline-block; padding: 6px 16px; border-radius: 999px;
        background: rgba(255,122,0,0.15); border: 1px solid rgba(255,122,0,0.5);
        color: #ffa24d; font-size: 0.85rem; letter-spacing: 1px;}
.hero h1 {font-size: 3rem; margin: 14px 0 6px 0; color: #ffffff;}
.hero h1 span {color: #ff7a00;}
.hero p {color: #a8a8b3; font-size: 1.1rem; max-width: 560px; margin: 0 auto;}
.cards {display: flex; gap: 14px; margin: 26px 0 10px 0; flex-wrap: wrap;}
.mini {flex: 1; min-width: 150px; background: rgba(255,255,255,0.04);
       border: 1px solid rgba(255,255,255,0.09); border-radius: 16px;
       padding: 16px; text-align: center;}
.mini .ico {font-size: 1.6rem;}
.mini .t {color: #fff; font-weight: 600; margin-top: 6px;}
.mini .d {color: #9a9aa6; font-size: 0.85rem; margin-top: 2px;}
[data-testid="stFileUploader"] section {
    background: rgba(255,122,0,0.06); border: 2px dashed rgba(255,122,0,0.55);
    border-radius: 18px; padding: 26px;
}
[data-testid="stFileUploader"] button {
    background: #ff7a00; color: #111; border: none; font-weight: 700;
}
.warn {margin-top: 26px; padding: 14px 18px; border-radius: 12px;
       background: rgba(255,255,255,0.04); border-left: 4px solid #ff7a00;
       color: #b9b9c4; font-size: 0.9rem;}
.result {padding: 30px; border-radius: 20px; text-align: center; margin: 22px 0;
         box-shadow: 0 10px 30px rgba(0,0,0,0.45);}
.result .big {font-size: 2.1rem; font-weight: 800; color: #fff;}
.result .small {font-size: 1.15rem; margin-top: 6px; color: #fff;}
.bar-row {display: flex; align-items: center; gap: 12px; margin: 9px 0;}
.bar-row .name {width: 120px; color: #e9e9ee;}
.bar-bg {flex: 1; height: 12px; background: rgba(255,255,255,0.1); border-radius: 8px;}
.bar-fill {height: 12px; border-radius: 8px; background: #ff7a00;}
.bar-row .pct {width: 60px; text-align: right; color: #e9e9ee;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {color: #111 !important;}
</style>
"""

st.markdown(BASE_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
      <div class="badge">AI MRI ANALYSIS</div>
      <h1>Neuro<span>Scan</span> AI</h1>
      <p>Upload a brain MRI image and the model will check for a tumor and
         tell you the likely type.</p>
    </div>
    <div class="cards">
      <div class="mini"><div class="ico">📤</div><div class="t">1. Upload</div>
        <div class="d">JPG or PNG MRI image</div></div>
      <div class="mini"><div class="ico">🧠</div><div class="t">2. Analyse</div>
        <div class="d">Deep learning model</div></div>
      <div class="mini"><div class="ico">📋</div><div class="t">3. Result</div>
        <div class="d">Tumor type and confidence</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    with st.spinner("Analysing the scan..."):
        model = get_model()
        h, w = model.input_shape[1:3]
        x = np.array(image.resize((w, h), Image.NEAREST), dtype="float32") / 255.0
        probs = model.predict(x[None], verbose=0)[0]
    name, conf = CLASSES[probs.argmax()], float(probs.max())

    if conf < 0.90 or (name == "notumor" and conf < 0.99):
        bg, big, small = "linear-gradient(135deg,#b26a00,#e0a100)", "NOT SURE", "Needs expert review"
        page = "radial-gradient(circle at 50% 0%, rgba(224,161,0,0.30), transparent 55%)"
    elif name == "notumor":
        bg, big, small = "linear-gradient(135deg,#1b7a3a,#2fb457)", "NO TUMOR DETECTED", f"By the model | Confidence {conf*100:.1f}%"
        page = "radial-gradient(circle at 50% 0%, rgba(47,180,87,0.30), transparent 55%)"
    else:
        bg, big, small = "linear-gradient(135deg,#a8141a,#e03a3e)", "YES, TUMOR DETECTED", f"Type: {name.capitalize()} | Confidence {conf*100:.1f}%"
        page = "radial-gradient(circle at 50% 0%, rgba(224,58,62,0.30), transparent 55%)"

    st.markdown(f"<style>.stApp {{background-image: {page}, linear-gradient(160deg,#0b0b0d,#14141a);}}</style>",
                unsafe_allow_html=True)
    st.markdown(f'<div class="result" style="background:{bg}"><div class="big">{big}</div>'
                f'<div class="small">{small}</div></div>', unsafe_allow_html=True)

    st.image(image, caption="Uploaded image", width=300)

    rows = ""
    for c, p in sorted(zip(CLASSES, probs), key=lambda t: -t[1]):
        label = "No tumor" if c == "notumor" else c.capitalize()
        rows += (f'<div class="bar-row"><div class="name">{label}</div>'
                 f'<div class="bar-bg"><div class="bar-fill" style="width:{p*100:.1f}%"></div></div>'
                 f'<div class="pct">{p*100:.1f}%</div></div>')
    st.markdown(f"<h3 style='color:#fff'>All scores</h3>{rows}", unsafe_allow_html=True)

st.markdown(
    '<div class="warn">Educational demo only. Not a medical diagnosis. '
    'The model often mislabels or misses glioma. Please consult a doctor.</div>',
    unsafe_allow_html=True,
)
