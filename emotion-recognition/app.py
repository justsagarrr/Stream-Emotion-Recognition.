"""Real-time streaming emotion recognition entry point."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from model_wrapper import EmotionClassifier, EmotionPrediction
from utils.face_detector import FaceBox, HaarCascadeFaceDetector


WINDOW_NAME = "Streaming Emotion Recognition"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming emotion recognition with OpenCV and FER.")
    parser.add_argument("--source", choices=("webcam", "video", "image"), default="webcam")
    parser.add_argument("--path", type=Path, help="Path to input video or image when --source is video/image.")
    parser.add_argument("--display", action="store_true", help="Show cv2.imshow window. Default is headless output.")
    parser.add_argument("--output", type=Path, help="Output file path. Defaults to output.mp4 or output.jpg.")
    parser.add_argument("--frame-limit", type=int, default=300, help="Maximum frames in headless webcam/video mode.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index for --source webcam.")
    parser.add_argument("--cascade-path", type=Path, help="Optional Haar cascade XML path.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.frame_limit < 1:
        raise ValueError("--frame-limit must be at least 1.")
    if args.source in {"image", "video"}:
        if not args.path:
            raise ValueError(f"--path is required when --source is {args.source}.")
        if not args.path.exists():
            raise FileNotFoundError(f"Input file does not exist: {args.path}")


def fatal(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def iter_image(path: Path) -> Iterator[np.ndarray]:
    frame = cv2.imread(str(path))
    if frame is None or frame.size == 0:
        raise ValueError(f"Could not read image at {path}. Check that the file exists and is a valid image.")
    yield frame


def iter_capture(cap: cv2.VideoCapture, frame_limit: int | None) -> Iterator[np.ndarray]:
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or frame.size == 0:
            print("WARNING: Skipping empty frame.", file=sys.stderr)
            continue
        yield frame
        count += 1
        if frame_limit is not None and count >= frame_limit:
            break


def open_capture(args: argparse.Namespace) -> cv2.VideoCapture:
    if args.source == "webcam":
        cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Webcam {args.camera_index} was not found or is in use. "
                "Try another --camera-index or use --source image/video."
            )
        return cap

    cap = cv2.VideoCapture(str(args.path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {args.path}")
    return cap


def annotate_frame(
    frame: np.ndarray,
    boxes: list[FaceBox],
    predictions: list[EmotionPrediction],
    fps: float,
) -> np.ndarray:
    annotated = frame.copy()
    for box, prediction in zip(boxes, predictions):
        x, y, w, h = box.x, box.y, box.w, box.h
        label = f"{prediction.label} {prediction.confidence:.2f}"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 170, 90), 2)
        text_y = max(22, y - 8)
        cv2.putText(annotated, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 30, 35), 4, cv2.LINE_AA)
        cv2.putText(annotated, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(annotated, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 30, 35), 4, cv2.LINE_AA)
    cv2.putText(annotated, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated


def classify_faces(
    frame: np.ndarray,
    boxes: list[FaceBox],
    classifier: EmotionClassifier,
) -> list[EmotionPrediction]:
    predictions: list[EmotionPrediction] = []
    height, width = frame.shape[:2]
    for box in boxes:
        x1 = max(0, box.x)
        y1 = max(0, box.y)
        x2 = min(width, box.x + box.w)
        y2 = min(height, box.y + box.h)
        face = frame[y1:y2, x1:x2]
        try:
            predictions.append(classifier.predict(face))
        except Exception as exc:
            print(f"WARNING: Face classification failed: {exc}", file=sys.stderr)
            predictions.append(EmotionPrediction("Neutral", 0.0))
    return predictions


def make_writer(output: Path, frame: np.ndarray, fps_hint: float) -> cv2.VideoWriter:
    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, max(1.0, fps_hint), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output}.")
    return writer


def process(args: argparse.Namespace) -> int:
    validate_args(args)
    detector = HaarCascadeFaceDetector(args.cascade_path)
    classifier = EmotionClassifier()

    output = args.output or Path("output.jpg" if args.source == "image" else "output.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    cap: cv2.VideoCapture | None = None
    frame_count = 0
    start_time = time.perf_counter()

    if args.source == "image":
        frames = iter_image(args.path)  # type: ignore[arg-type]
        fps_hint = 1.0
    else:
        cap = open_capture(args)
        fps_hint = cap.get(cv2.CAP_PROP_FPS) or 30.0
        limit = args.frame_limit if not args.display else None
        frames = iter_capture(cap, limit)

    try:
        for frame in frames:
            frame_started = time.perf_counter()
            boxes = detector.detect(frame)
            predictions = classify_faces(frame, boxes, classifier)
            elapsed = max(time.perf_counter() - frame_started, 1e-6)
            fps = 1.0 / elapsed
            annotated = annotate_frame(frame, boxes, predictions, fps)
            frame_count += 1

            if args.display:
                cv2.imshow(WINDOW_NAME, annotated)
                wait_ms = 0 if args.source == "image" else 1
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break
            elif args.source == "image":
                if not cv2.imwrite(str(output), annotated):
                    raise RuntimeError(f"Could not write output image to {output}.")
            else:
                if writer is None:
                    writer = make_writer(output, annotated, fps_hint)
                writer.write(annotated)

            if not args.display:
                print(f"frame={frame_count} faces={len(boxes)} fps={fps:.2f}")
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if args.display:
            cv2.destroyAllWindows()

    if frame_count == 0:
        raise RuntimeError("No frames were processed. Check the input source.")

    total_elapsed = max(time.perf_counter() - start_time, 1e-6)
    print(f"Processed {frame_count} frame(s). Average FPS: {frame_count / total_elapsed:.2f}. Output: {output}")
    return 0


def main() -> int:
    args = parse_args()
    try:
        return process(args)
    except Exception as exc:
        return fatal(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
