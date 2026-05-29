from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from deepfake_detector import (
    DEFAULT_CLASSICAL_MODEL_PATH,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    load_media_features,
)


import pickle


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024
UPLOAD_DIR.mkdir(exist_ok=True)


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def load_detector():
    if not DEFAULT_CLASSICAL_MODEL_PATH.exists():
        raise RuntimeError("Model file deepfake_detector_classical.pkl was not found. Run train-classical first.")

    with DEFAULT_CLASSICAL_MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def predict_upload(path: Path) -> dict:
    payload = load_detector()
    samples, media_type = load_media_features(path, max_frames=20, frame_step=30)
    predictions = payload["model"].predict(samples)
    ai_probability = float(predictions.mean())
    label = "AI GENERATED" if ai_probability >= 0.5 else "REAL / NOT AI GENERATED"
    confidence = ai_probability if label == "AI GENERATED" else 1.0 - ai_probability

    return {
        "filename": path.name,
        "media_type": media_type,
        "label": label,
        "confidence": confidence,
        "ai_probability": ai_probability,
        "validation_accuracy": payload.get("validation_accuracy"),
        "frames_analyzed": len(samples) if media_type == "video" else None,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("media")
        if not uploaded_file or uploaded_file.filename == "":
            error = "Choose an image or video file first."
        elif not allowed_file(uploaded_file.filename):
            error = "Unsupported file type. Upload JPG, PNG, WEBP, MP4, AVI, MOV, MKV, or WMV."
        else:
            filename = secure_filename(uploaded_file.filename)
            upload_name = f"{uuid4().hex}_{filename}"
            upload_path = UPLOAD_DIR / upload_name
            uploaded_file.save(upload_path)

            try:
                result = predict_upload(upload_path)
            except Exception as exc:
                error = str(exc)

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
