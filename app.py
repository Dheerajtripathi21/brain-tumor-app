# test
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

REPO_ID = "Dheeraj-2121/brain-tumor-mri"
CLASSES = ['pituitary', 'meningioma', 'glioma', 'notumor']


@st.cache_resource
def get_model():
    path = hf_hub_download(REPO_ID, "brain_model.keras")
    return tf.keras.models.load_model(path, compile=False)


st.title("Brain MRI Classifier")
st.warning("Educational demo only. Not a medical diagnosis. "
           "The model often misses or mislabels glioma. Please consult a doctor.")

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    model = get_model()
    h, w = model.input_shape[1:3]
    x = np.array(image.resize((w, h), Image.NEAREST), dtype="float32") / 255.0
    probs = model.predict(x[None], verbose=0)[0]
    name, conf = CLASSES[probs.argmax()], probs.max()

    if conf < 0.90 or (name == 'notumor' and conf < 0.99):
        st.info("Not sure. Needs expert review.")
    elif name == 'notumor':
        st.success("No tumor detected by the model")
    else:
        st.error(f"Model prediction: {name}")

    for c, p in zip(CLASSES, probs):
        st.write(f"{c}: {p * 100:.1f}%")
