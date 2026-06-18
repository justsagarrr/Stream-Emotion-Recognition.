"""Face detector abstraction.

The default implementation uses OpenCV's bundled Haar cascade. The class shape
keeps detector setup and inference behind a small interface so a DNN detector
can be added later without changing the application loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    """A detected face bounding box in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int


class FaceDetector:
    """Interface for face detectors."""

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        """Return face boxes for a BGR frame."""
        raise NotImplementedError


class HaarCascadeFaceDetector(FaceDetector):
    """OpenCV Haar cascade face detector."""

    def __init__(
        self,
        cascade_path: str | Path | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (40, 40),
    ) -> None:
        resolved = Path(cascade_path) if cascade_path else Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not resolved.exists():
            raise FileNotFoundError(
                f"Missing Haar cascade XML at {resolved}. Reinstall opencv-python or pass --cascade-path."
            )

        self._classifier = cv2.CascadeClassifier(str(resolved))
        if self._classifier.empty():
            raise RuntimeError(f"OpenCV could not load Haar cascade XML at {resolved}.")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        if frame_bgr.size == 0:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        boxes = self._classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        return [FaceBox(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]
