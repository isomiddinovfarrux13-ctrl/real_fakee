import os
import tempfile
import cv2
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, render_template, request
from torchvision import models, transforms

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB limit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
CLASSES = ("real", "fake")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(2)

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def load_model():
    m = models.efficientnet_b0(weights=None)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 2),
    )
    state_dict = torch.load(MODEL_PATH, map_location=device)
    m.load_state_dict(state_dict)
    m.to(device)
    m.eval()
    return m

model = load_model()

def predict_video(video_path, num_frames=12):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Videoni ochib bo'lmadi.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Videoda kadrlar topilmadi.")

    step = max(1, total_frames // num_frames)
    target_indices = {i * step for i in range(num_frames) if i * step < total_frames}

    probs_list = []
    idx = 0

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in target_indices:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                tensor_img = val_transform(pil_img).unsqueeze(0).to(device)
                logits = model(tensor_img)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
                probs_list.append(probs)
            idx += 1

    cap.release()

    if not probs_list:
        raise ValueError("Kadrlar o'qilmadi.")

    mean_probs = torch.stack(probs_list).mean(dim=0)
    pred_idx = mean_probs.argmax().item()
    return {
        "label": CLASSES[pred_idx].upper(),
        "confidence": round(mean_probs[pred_idx].item() * 100, 1),
        "real_prob": round(mean_probs[0].item() * 100, 1),
        "fake_prob": round(mean_probs[1].item() * 100, 1),
        "frames": len(probs_list),
    }

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("video")
        if not file or file.filename == "":
            error = "Iltimos, video fayl tanlang."
        else:
            ext = os.path.splitext(file.filename)[1].lower() or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                file.save(tmp.name)
                tmp_path = tmp.name
            try:
                result = predict_video(tmp_path, num_frames=12)
            except Exception as e:
                error = f"Xatolik: {e}"
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    return render_template("index.html", result=result, error=error)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
