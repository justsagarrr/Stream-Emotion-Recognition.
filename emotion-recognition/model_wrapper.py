"""Emotion classification wrapper around the FER PyPI package."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils.preprocess import preprocess_face


EMOTIONS: tuple[str, ...] = ("Happy", "Sad", "Angry", "Surprise", "Fear", "Neutral", "Disgust")

_FER_TO_APP_LABEL = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "surprise": "Surprise",
    "fear": "Fear",
    "neutral": "Neutral",
    "disgust": "Disgust",
}


@dataclass(frozen=True)
class EmotionPrediction:
    """Top emotion prediction for one face."""

    label: str
    confidence: float


class EmotionClassifier:
    """Classify face crops with FER's bundled FER2013-trained Keras model."""

    def __init__(self) -> None:
        try:
            from fer import FER
        except ImportError as exc:
            raise RuntimeError(
                "The 'fer' package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self._fer = FER(mtcnn=False)
        except Exception as exc:  # FER may raise model-loading errors from Keras.
            raise RuntimeError(
                "Could not initialize the FER emotion model. Reinstall dependencies with "
                "'pip install -r requirements.txt'."
            ) from exc

    def predict(self, face_bgr: np.ndarray) -> EmotionPrediction:
        """Return the most likely emotion for a BGR face crop."""
        if face_bgr.size == 0:
            raise ValueError("Cannot classify an empty face crop.")

        # Keep the required 48x48 grayscale normalized input contract explicit.
        _ = preprocess_face(face_bgr)

        height, width = face_bgr.shape[:2]
        try:
            # Reuse the face already detected by the application. Running
            # FER's detector again often fails on a tightly cropped face.
            emotions = self._fer.detect_emotions(
                face_bgr,
                face_rectangles=[(0, 0, width, height)],
            )
        except Exception as exc:
            raise RuntimeError("FER failed while classifying a detected face crop.") from exc

        if not emotions:
            return EmotionPrediction("Neutral", 0.0)

        scores: dict[str, float] = emotions[0].get("emotions", {})
        if not scores:
            return EmotionPrediction("Neutral", 0.0)

        fer_label, confidence = max(scores.items(), key=lambda item: item[1])
        return EmotionPrediction(_FER_TO_APP_LABEL.get(fer_label, fer_label.title()), float(confidence))
