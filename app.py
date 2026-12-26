import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

REPO_ID = "Dheeraj-2121/brain-tumor-mri"
CLASSES = ["pituitary", "meningioma", "glioma", "notumor"]

st.set_page_config(page_title="Brain MRI Classifier", page_icon="🧠")


@st.cache_resource
def get_model():
    path = hf_hub_download(REPO_ID, "brain_model.keras")
    return tf.keras.models.load_model(path, compile=False)


def show_result(page_color, card_color, title, subtitle):
    # Fixed text color keeps the page readable in dark mode too
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {page_color}; }}
        .stApp, .stApp p, .stApp label, .stApp h1, .stApp h3 {{ color: #1a1a1a; }}
        .card {{ background: {card_color}; padding: 28px; border-radius: 18px;
                 text-align: center; margin: 18px 0; }}
        .card div {{ color: white; }}
        </style>
        <div class="card">
          <div style="font-size:2rem;font-weight:700">{title}</div>
          <div style="font-size:1.2rem">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("🧠 Brain MRI Classifier")
st.write("Educational demo only. Not a medical diagnosis. "
         "The model often mislabels or misses glioma. Please consult a doctor.")

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    model = get_model()
    h, w = model.input_shape[1:3]
    x = np.array(image.resize((w, h), Image.NEAREST), dtype="float32") / 255.0
    probs = model.predict(x[None], verbose=0)[0]
    name, conf = CLASSES[probs.argmax()], float(probs.max())

    if conf < 0.90 or (name == "notumor" and conf < 0.99):
        show_result("#fff8e1", "#a86500", "NOT SURE", "Needs expert review")
    elif name == "notumor":
        show_result("#e8f5e9", "#2e7d32", "NO TUMOR DETECTED",
                    f"By the model, confidence {conf * 100:.1f}%")
    else:
        show_result("#ffebee", "#c62828", "YES, TUMOR DETECTED",
                    f"Type: {name.capitalize()} | Confidence {conf * 100:.1f}%")

    st.image(image, caption="Uploaded image", width=300)
    st.subheader("All scores")
    for c, p in zip(CLASSES, probs):
        label = "No tumor" if c == "notumor" else c.capitalize()
        st.write(f"{label}: {p * 100:.1f}%")
        st.progress(float(p))

