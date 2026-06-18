"""Image preprocessing helpers for emotion recognition."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_face(face_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR face crop to normalized 48x48 grayscale model input.

    Returns an array shaped ``(1, 48, 48, 1)`` with pixel values in ``[0, 1]``.
    The app uses this for validation and to keep the model input contract
    explicit even though the selected FER package owns its internal inference.
    """
    if face_bgr.size == 0:
        raise ValueError("Cannot preprocess an empty face crop.")

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return normalized.reshape(1, 48, 48, 1)
