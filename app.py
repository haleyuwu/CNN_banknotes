import os, io, json, base64, time
from typing import List, Tuple
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

# ---------- Load model & labels ----------
MODEL_PATH = os.environ.get("MODEL_PATH", "model.h5")
LABELS_PATH = os.environ.get("LABELS_PATH", "labels.json")

# Tải model (compile=False để load nhanh hơn; không ảnh hưởng predict)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    label_meta = json.load(f)

# Lấy kích thước ảnh dùng khi train (fallback 224)
IMG_SIZE = int(label_meta.get("image_size", 224))

# Lấy mapping index -> class theo thứ tự chỉ số
if "idx_to_class" in label_meta:
    idx_to_class = [label_meta["idx_to_class"][str(i)] for i in range(len(label_meta["idx_to_class"]))]
elif "class_indices" in label_meta:
    # class_indices: {name: idx}  -> đảo ngược về list theo idx
    inv = {v: k for k, v in label_meta["class_indices"].items()}
    idx_to_class = [inv[i] for i in range(len(inv))]
else:
    raise RuntimeError("labels.json thiếu idx_to_class hoặc class_indices")

# Định dạng hiển thị đẹp: "000200" -> "200.000 đ"
def pretty_label(code: str) -> str:
    try:
        v = int(code)
        return f"{v:,}".replace(",", ".") + " đ"
    except Exception:
        return code

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------- Flask ----------
app = Flask(__name__)

def preprocess_image(file_bytes: bytes) -> Tuple[np.ndarray, str]:
    """Trả về (tensor [1,H,W,3], data_uri để hiển thị)."""
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)  # sửa xoay EXIF nếu có

    # Tạo preview base64
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    # Resize theo kích thước train
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)

    # Lưu ý: model đã có layer Rescaling(1./255) bên trong train.py,
    # nên ở đây KHÔNG cần chia 255 nữa.
    arr = np.expand_dims(arr, axis=0)  # [1,H,W,3]
    return arr, data_uri

def topk_from_probs(probs: np.ndarray, k: int = 3):
    idx = np.argsort(probs)[::-1][:k]
    return [(int(i), float(probs[i])) for i in idx]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html", error="Vui lòng chọn một ảnh."), 400
    file = request.files["image"]
    ext = os.path.splitext(file.filename.lower())[-1]
    if ext not in ALLOWED_EXT:
        return render_template("index.html", error="Định dạng không hỗ trợ. Hãy dùng JPG/PNG/BMP/WebP."), 400

    file_bytes = file.read()
    try:
        x, data_uri = preprocess_image(file_bytes)
    except Exception as e:
        return render_template("index.html", error=f"Lỗi đọc ảnh: {e}"), 400

    t0 = time.time()
    probs = model.predict(x, verbose=0)[0]  # [num_classes]
    elapsed_ms = (time.time() - t0) * 1000.0

    topk = topk_from_probs(probs, k=min(5, len(idx_to_class)))
    results = []
    for i, p in topk:
        code = idx_to_class[i]
        results.append({
            "code": code,
            "pretty": pretty_label(code),
            "prob": round(float(p) * 100.0, 2)
        })

    return render_template(
        "index.html",
        result={
            "img_data": data_uri,
            "preds": results,
            "elapsed_ms": f"{elapsed_ms:.1f}",
            "img_size": IMG_SIZE
        }
    )

# Tuỳ chọn: API JSON
@app.route("/api/predict", methods=["POST"])
def api_predict():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image"}), 400
    x, _ = preprocess_image(file.read())
    probs = model.predict(x, verbose=0)[0]
    topk = topk_from_probs(probs, k=min(5, len(idx_to_class)))
    payload = [
        {"label": idx_to_class[i], "pretty": pretty_label(idx_to_class[i]), "prob": float(p)}
        for i, p in topk
    ]
    return jsonify({"topk": payload, "img_size": IMG_SIZE})

if __name__ == "__main__":
    # Chạy: python app.py  (mặc định port 5000)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
