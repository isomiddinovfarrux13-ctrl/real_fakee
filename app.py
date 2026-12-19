import os
import tempfile
import urllib.request

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CLASSES = ("real", "fake")
IMG_SIZE = 224
NUM_FRAMES = 24
MODEL_PATH = "best.pt"


def build_model():
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(m.classifier[1].in_features, 2),
    )
    return m


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model():
    m = build_model()
    m.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return m.to(device).eval()


tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_face_cascade():
    name = "haarcascade_frontalface_default.xml"
    candidates = []
    try:
        candidates.append(cv2.data.haarcascades + name)
    except AttributeError:
        pass
    candidates.append(os.path.join(os.path.dirname(cv2.__file__), "data", name))
    candidates.append(name)
    for p in candidates:
        if os.path.exists(p):
            return cv2.CascadeClassifier(p)
    try:
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/" + name,
            name,
        )
        return cv2.CascadeClassifier(name)
    except Exception:
        return None


face_cascade = load_face_cascade()


def crop_face(frame_bgr):
    # cascade topilmasa, butun kadrdan foydalanamiz
    if face_cascade is None or face_cascade.empty():
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return frame_bgr
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad = int(0.2 * max(w, h))
    y0, x0 = max(0, y - pad), max(0, x - pad)
    return frame_bgr[y0:y + h + pad, x0:x + w + pad]


def predict_video(path, model):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), NUM_FRAMES).astype(int)
    probs_list = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        face = crop_face(frame)
        img = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        x = tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs_list.append(torch.softmax(model(x), dim=1)[0].cpu())
    cap.release()
    if not probs_list:
        return None
    return torch.stack(probs_list).mean(dim=0)


# ================== SAHIFA ==================
st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="centered")

st.markdown("""
<style>
.title {text-align:center; font-size:38px; font-weight:800;}
.sub {text-align:center; color:#888; margin-bottom:25px;}
.card {padding:22px; border-radius:16px; text-align:center;
       font-size:28px; font-weight:700; margin-top:15px;}
.real {background:#e6f7ec; color:#14833b; border:2px solid #14833b;}
.fake {background:#fdeaea; color:#c62828; border:2px solid #c62828;}
</style>
<div class="title">🕵️ Deepfake Detector</div>
<div class="sub">Video haqiqiymi yoki sun'iy intellekt yasaganmi — tekshiring</div>
""", unsafe_allow_html=True)

model = load_model()
file = st.file_uploader("Video yuklang", type=["mp4", "avi", "mov", "mkv"])

if file:
    st.video(file)
    if st.button("Tekshirish", type="primary", use_container_width=True):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(file.read())
            path = tmp.name
        with st.spinner("Tahlil qilinmoqda..."):
            probs = predict_video(path, model)
        os.remove(path)
        if probs is None:
            st.error("Videodan kadr o'qib bo'lmadi.")
        else:
            idx = int(probs.argmax())
            label = CLASSES[idx]
            conf = float(probs[idx]) * 100
            css = "real" if label == "real" else "fake"
            st.markdown(
                f'<div class="card {css}">{label.upper()} ({conf:.1f}% ishonch)</div>',
                unsafe_allow_html=True)
            st.progress(float(probs[0]), text=f"{CLASSES[0]}: {probs[0]*100:.1f}%")
            st.progress(float(probs[1]), text=f"{CLASSES[1]}: {probs[1]*100:.1f}%")
