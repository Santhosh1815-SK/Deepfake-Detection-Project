import argparse
import os
import pickle
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (224, 224)
DEFAULT_MODEL_PATH = Path("deepfake_detector.keras")
DEFAULT_CLASSICAL_MODEL_PATH = Path("deepfake_detector_classical.pkl")
REAL_VIDEO_DIR = Path("dataset/original_sequences/youtube/c23/videos")
FAKE_VIDEO_DIR = Path("dataset/manipulated_sequences/Deepfakes/c23/videos")
REAL_FRAME_DIR = Path("real_frames")
FAKE_FRAME_DIR = Path("fake_frames")
MPL_CACHE_DIR = Path(".cache/matplotlib")
KERAS_CACHE_DIR = Path(".cache/keras")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def prepare_tensorflow_import() -> None:
    MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    KERAS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))
    os.environ.setdefault("KERAS_HOME", str(KERAS_CACHE_DIR.resolve()))


def ensure_dir(path: Path) -> None:
    if path.exists() and path.is_file() and path.stat().st_size == 0:
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def extract_frames(video_dir: Path, output_dir: Path, max_frames: int, frame_step: int) -> int:
    ensure_dir(output_dir)
    saved = 0

    for video_path in sorted(video_dir.glob("*.mp4")):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Skipping unreadable video: {video_path}")
            continue

        frame_index = 0
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % frame_step == 0:
                frame = cv2.resize(frame, IMAGE_SIZE)
                cv2.imwrite(str(output_dir / f"frame_{saved:05d}.jpg"), frame)
                saved += 1

            frame_index += 1

        cap.release()
        if saved >= max_frames:
            break

    return saved


def load_frame_dataset(real_dir: Path, fake_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []

    for label, frame_dir in ((0, real_dir), (1, fake_dir)):
        for image_path in sorted(frame_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            image = cv2.resize(image, IMAGE_SIZE)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image.astype("float32") / 255.0)
            labels.append(label)

    if not images:
        raise RuntimeError("No training frames found. Run the extract command first.")

    return np.asarray(images, dtype="float32"), np.asarray(labels, dtype="float32")


def extract_handcrafted_features(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    low_res_pixels = cv2.resize(gray, (32, 32)).reshape(-1).astype("float32") / 255.0

    color_histograms = []
    for channel in range(3):
        histogram = cv2.calcHist([hsv], [channel], None, [32], [0, 256]).reshape(-1)
        color_histograms.extend(histogram)
    color_histograms = np.asarray(color_histograms, dtype="float32")
    color_histograms /= color_histograms.sum() + 1e-6

    sharpness = np.asarray([cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0], dtype="float32")
    edge_density = np.asarray([cv2.Canny(gray, 80, 160).mean() / 255.0], dtype="float32")
    return np.concatenate([low_res_pixels, color_histograms, sharpness, edge_density])


def load_feature_dataset(real_dir: Path, fake_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []

    for label, frame_dir in ((0, real_dir), (1, fake_dir)):
        for image_path in sorted(frame_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            features.append(extract_handcrafted_features(image))
            labels.append(label)

    if not features:
        raise RuntimeError("No training frames found. Run the extract command first.")

    return np.asarray(features, dtype="float32"), np.asarray(labels, dtype="int32")


def train_classical_model(real_dir: Path, fake_dir: Path, model_path: Path) -> None:
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    x, y = load_feature_dataset(real_dir, fake_dir)
    if len(np.unique(y)) != 2:
        raise RuntimeError("Training needs both real and fake frames.")

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    model = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=10000))
    model.fit(x_train, y_train)
    validation_accuracy = accuracy_score(y_val, model.predict(x_val))

    model.fit(x, y)
    payload = {
        "model": model,
        "validation_accuracy": float(validation_accuracy),
        "classes": {0: "REAL / NOT AI GENERATED", 1: "AI GENERATED"},
    }
    with model_path.open("wb") as model_file:
        pickle.dump(payload, model_file)

    print(f"Saved model to {model_path}")
    print(f"Validation accuracy: {validation_accuracy:.2%}")
    if validation_accuracy < 0.75:
        print("Warning: validation accuracy is below the requested 75% target.")


def build_model():
    prepare_tensorflow_import()
    import tensorflow as tf

    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights="imagenet",
        )
        print("Using MobileNetV2 ImageNet pretrained weights.")
    except Exception as exc:
        print(f"Could not load pretrained weights ({exc}). Training MobileNetV2 from scratch.")
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights=None,
        )

    base_model.trainable = False

    inputs = tf.keras.layers.Input(shape=(224, 224, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.04)(x)
    x = tf.keras.layers.RandomZoom(0.08)(x)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fine_tune_model(model, x_train, y_train, x_val, y_val, epochs: int, batch_size: int):
    import tensorflow as tf

    base_model = next(
        (layer for layer in model.layers if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2")),
        None,
    )
    if base_model is None:
        return model

    base_model.trainable = True
    for layer in base_model.layers[:-35]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00003),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=max(2, epochs // 2),
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=3,
                restore_best_weights=True,
            )
        ],
    )
    return model


def build_small_model():
    prepare_tensorflow_import()
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def train_model(real_dir: Path, fake_dir: Path, model_path: Path, epochs: int, batch_size: int) -> None:
    x, y = load_frame_dataset(real_dir, fake_dir)
    if len(np.unique(y)) != 2:
        raise RuntimeError("Training needs both real and fake frames.")
    if len(y) < 4:
        raise RuntimeError("Training needs at least 4 frames. Run extract with a higher --max-frames value.")

    order = np.random.default_rng(42).permutation(len(y))
    x = x[order]
    y = y[order]

    split = max(1, int(len(y) * 0.8))
    if split >= len(y):
        split = len(y) - 1

    prepare_tensorflow_import()
    import tensorflow as tf

    model = build_model()
    history = model.fit(
        x[:split],
        y[:split],
        validation_data=(x[split:], y[split:]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=4,
                restore_best_weights=True,
            )
        ],
    )
    best_val_accuracy = max(history.history.get("val_accuracy", [0.0]))
    if best_val_accuracy < 0.8:
        print("Validation accuracy is below 80%; running fine-tuning pass.")
        model = fine_tune_model(model, x[:split], y[:split], x[split:], y[split:], epochs, batch_size)

    _, val_accuracy = model.evaluate(x[split:], y[split:], verbose=0)
    model.save(model_path)
    print(f"Saved model to {model_path}")
    print(f"Final validation accuracy: {val_accuracy:.2%}")


def sample_video_frames(video_path: Path, max_frames: int, frame_step: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames = []
    frame_index = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % frame_step == 0:
            frame = cv2.resize(frame, IMAGE_SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype("float32") / 255.0)

        frame_index += 1

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames could be read from video: {video_path}")

    return np.asarray(frames, dtype="float32")


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not open image: {image_path}")

    image = cv2.resize(image, IMAGE_SIZE)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.asarray([image.astype("float32") / 255.0], dtype="float32")


def load_image_bgr(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not open image: {image_path}")
    return image


def load_media_samples(media_path: Path, max_frames: int, frame_step: int) -> tuple[np.ndarray, str]:
    suffix = media_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return load_image(media_path), "image"
    if suffix in VIDEO_EXTENSIONS:
        return sample_video_frames(media_path, max_frames, frame_step), "video"

    raise RuntimeError(
        f"Unsupported file type: {media_path.suffix}. "
        f"Use an image ({', '.join(sorted(IMAGE_EXTENSIONS))}) "
        f"or video ({', '.join(sorted(VIDEO_EXTENSIONS))})."
    )


def sample_video_frames_bgr(video_path: Path, max_frames: int, frame_step: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames = []
    frame_index = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_step == 0:
            frames.append(frame)
        frame_index += 1

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames could be read from video: {video_path}")
    return frames


def load_media_features(media_path: Path, max_frames: int, frame_step: int) -> tuple[np.ndarray, str]:
    suffix = media_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return np.asarray([extract_handcrafted_features(load_image_bgr(media_path))]), "image"
    if suffix in VIDEO_EXTENSIONS:
        frames = sample_video_frames_bgr(media_path, max_frames, frame_step)
        return np.asarray([extract_handcrafted_features(frame) for frame in frames]), "video"

    raise RuntimeError(
        f"Unsupported file type: {media_path.suffix}. "
        f"Use an image ({', '.join(sorted(IMAGE_EXTENSIONS))}) "
        f"or video ({', '.join(sorted(VIDEO_EXTENSIONS))})."
    )


def resolve_model_path(model_path: Path) -> Path:
    if model_path.exists():
        return model_path

    fallback_model = Path("smoke_detector.keras")
    if model_path == DEFAULT_MODEL_PATH and fallback_model.exists():
        print(f"Model not found: {model_path}. Using test model: {fallback_model}")
        return fallback_model

    raise RuntimeError(f"Model not found: {model_path}. Run the train command first.")


def predict_with_classical_model(media_path: Path, model_path: Path, max_frames: int, frame_step: int) -> None:
    if not media_path.exists():
        raise RuntimeError(f"Input file not found: {media_path}")

    with model_path.open("rb") as model_file:
        payload = pickle.load(model_file)

    samples, media_type = load_media_features(media_path, max_frames, frame_step)
    model = payload["model"]
    predictions = model.predict(samples)
    ai_probability = float(np.mean(predictions))
    label = "AI GENERATED" if ai_probability >= 0.5 else "REAL / NOT AI GENERATED"
    confidence = ai_probability if label == "AI GENERATED" else 1.0 - ai_probability

    print(f"Input type: {media_type}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"AI-generated probability: {ai_probability:.2%}")
    if "validation_accuracy" in payload:
        print(f"Model validation accuracy: {payload['validation_accuracy']:.2%}")
    if media_type == "video":
        print(f"Frames analyzed: {len(samples)}")


def predict_media(media_path: Path, model_path: Path, max_frames: int, frame_step: int) -> None:
    if model_path == DEFAULT_MODEL_PATH and DEFAULT_CLASSICAL_MODEL_PATH.exists():
        predict_with_classical_model(media_path, DEFAULT_CLASSICAL_MODEL_PATH, max_frames, frame_step)
        return
    if model_path.suffix.lower() == ".pkl":
        predict_with_classical_model(media_path, model_path, max_frames, frame_step)
        return

    prepare_tensorflow_import()
    import tensorflow as tf

    if not media_path.exists():
        raise RuntimeError(f"Input file not found: {media_path}")

    model_path = resolve_model_path(model_path)
    model = tf.keras.models.load_model(model_path)
    samples, media_type = load_media_samples(media_path, max_frames, frame_step)
    probabilities = model.predict(samples, verbose=0).reshape(-1)
    ai_probability = float(np.mean(probabilities))
    label = "AI GENERATED" if ai_probability >= 0.5 else "REAL / NOT AI GENERATED"
    confidence = ai_probability if label == "AI GENERATED" else 1.0 - ai_probability

    print(f"Input type: {media_type}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"AI-generated probability: {ai_probability:.2%}")
    if media_type == "video":
        print(f"Frames analyzed: {len(samples)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and run a simple deepfake detector.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="Extract real and fake training frames.")
    extract_parser.add_argument("--max-frames", type=int, default=500)
    extract_parser.add_argument("--frame-step", type=int, default=30)

    train_parser = subparsers.add_parser("train", help="Train the detector from extracted frames.")
    train_parser.add_argument("--real-dir", type=Path, default=REAL_FRAME_DIR)
    train_parser.add_argument("--fake-dir", type=Path, default=FAKE_FRAME_DIR)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--batch-size", type=int, default=16)

    classical_parser = subparsers.add_parser("train-classical", help="Train the higher-accuracy local image-feature detector.")
    classical_parser.add_argument("--real-dir", type=Path, default=REAL_FRAME_DIR)
    classical_parser.add_argument("--fake-dir", type=Path, default=FAKE_FRAME_DIR)
    classical_parser.add_argument("--model", type=Path, default=DEFAULT_CLASSICAL_MODEL_PATH)

    predict_parser = subparsers.add_parser("predict", help="Predict whether an image or video is AI generated.")
    predict_parser.add_argument("media", type=Path)
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument("--max-frames", type=int, default=30)
    predict_parser.add_argument("--frame-step", type=int, default=30)

    args = parser.parse_args()

    if args.command == "extract":
        real_count = extract_frames(REAL_VIDEO_DIR, REAL_FRAME_DIR, args.max_frames, args.frame_step)
        fake_count = extract_frames(FAKE_VIDEO_DIR, FAKE_FRAME_DIR, args.max_frames, args.frame_step)
        print(f"Extracted {real_count} real frames and {fake_count} fake frames.")
    elif args.command == "train":
        train_model(args.real_dir, args.fake_dir, args.model, args.epochs, args.batch_size)
    elif args.command == "train-classical":
        train_classical_model(args.real_dir, args.fake_dir, args.model)
    elif args.command == "predict":
        predict_media(args.media, args.model, args.max_frames, args.frame_step)


if __name__ == "__main__":
    main()
