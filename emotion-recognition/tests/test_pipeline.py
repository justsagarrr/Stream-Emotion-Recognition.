"""Headless smoke test for the full image pipeline.

The test downloads a small public face sample if it is not already present.
If the environment has no internet access, download the file manually from the
URL below and place it at tests/assets/sample_face.jpg.
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2

from model_wrapper import EmotionClassifier


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "tests" / "assets"
SAMPLE_IMAGE = ASSET_DIR / "sample_face.jpg"
SAMPLE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
OUTPUT_IMAGE = ROOT / "tests" / "assets" / "smoke_output.jpg"


def ensure_sample_image() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if SAMPLE_IMAGE.exists():
        return

    try:
        urllib.request.urlretrieve(SAMPLE_URL, SAMPLE_IMAGE)
    except Exception as exc:
        raise RuntimeError(
            f"Sample image is missing and could not be downloaded. Manually download {SAMPLE_URL} "
            f"to {SAMPLE_IMAGE} and rerun the test."
        ) from exc


def test_image_pipeline_headless() -> None:
    ensure_sample_image()
    if OUTPUT_IMAGE.exists():
        OUTPUT_IMAGE.unlink()

    cmd = [
        sys.executable,
        str(ROOT / "app.py"),
        "--source",
        "image",
        "--path",
        str(SAMPLE_IMAGE),
        "--output",
        str(OUTPUT_IMAGE),
    ]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=120)

    assert result.returncode == 0, result.stderr + result.stdout
    assert OUTPUT_IMAGE.exists()
    assert OUTPUT_IMAGE.stat().st_size > 0
    assert "Average FPS" in result.stdout


def test_classifier_uses_existing_face_crop() -> None:
    ensure_sample_image()
    image = cv2.imread(str(SAMPLE_IMAGE))
    assert image is not None

    prediction = EmotionClassifier().predict(image)

    assert prediction.label in {
        "Happy", "Sad", "Angry", "Surprise", "Fear", "Neutral", "Disgust"
    }
    assert prediction.confidence > 0.0
