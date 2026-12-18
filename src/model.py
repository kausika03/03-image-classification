from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = {0: "Cat", 1: "Dog"}
IMAGE_SIZE = (50, 50)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize to 50x50 RGB and flatten to 1D feature vector."""
    img = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.flatten()


def _generate_synthetic_pet_features(n_samples: int = 300, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate separable synthetic 50x50x3 image vectors for demo/CI training."""
    rng = np.random.default_rng(random_state)
    n_features = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3
    X_cat = rng.normal(0.35, 0.15, (n_samples // 2, n_features)).clip(0, 1)
    X_dog = rng.normal(0.65, 0.15, (n_samples // 2, n_features)).clip(0, 1)
    X = np.vstack([X_cat, X_dog])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    return X, y


def train_and_save(
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "svm_pet_classifier.joblib",
) -> Tuple[Pipeline, Dict[str, float]]:
    X, y = _generate_synthetic_pet_features()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.80, random_state=42)),
        ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    metrics = {"accuracy": float(accuracy_score(y_test, preds))}

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metrics": metrics, "classes": CLASSES}, artifact_path)
    return pipeline, metrics


def load_artifact(
    artifact_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "svm_pet_classifier.joblib",
) -> dict | None:
    if artifact_path.exists():
        return joblib.load(artifact_path)
    return None


def predict_image(image: Image.Image, artifact: dict | None = None) -> Tuple[str, float]:
    if artifact is None:
        artifact = load_artifact()
    if artifact is None:
        pipeline, _ = train_and_save()
    else:
        pipeline = artifact["pipeline"]
    feat = preprocess_image(image).reshape(1, -1)
    probs = pipeline.predict_proba(feat)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])


if __name__ == "__main__":
    _, m = train_and_save()
    print(f"Image Classification (PCA+SVM) -> Accuracy: {m['accuracy']*100:.2f}%")
