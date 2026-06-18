# Streaming Emotion Recognition

Real-time emotion recognition in Python using OpenCV for capture and face
detection, plus the `fer` package for emotion inference.

## Model Approach

This project uses the `fer` PyPI package, which includes a Keras model trained
on FER2013. You do not need to supply a dataset or train a model before the
first run.

Face preprocessing is defined in `utils/preprocess.py`: each crop is converted
to 48x48 grayscale and normalized to `[0, 1]`.

## Setup

Use Python 3.10 or 3.11.

```powershell
cd C:\Users\sivas\emotion-recognition
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment's Python directly avoids PowerShell execution
policy errors from `Activate.ps1`.

## Run

Webcam with a display window. Press `q` to exit:

```powershell
.\.venv\Scripts\python.exe app.py --source webcam --display
```

Webcam without a window, writing `output.mp4`:

```powershell
.\.venv\Scripts\python.exe app.py --source webcam --frame-limit 300
```

Video file:

```powershell
.\.venv\Scripts\python.exe app.py --source video --path path\to\input.mp4 --output output.mp4
```

Single image:

```powershell
.\.venv\Scripts\python.exe app.py --source image --path path\to\face.jpg --output output.jpg
```

## Verify It Works Without a Webcam

The smoke test runs the full image pipeline headlessly using the included
sample image and writes `tests/assets/smoke_output.jpg`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_pipeline.py
```

Expected result: two tests pass.

If `tests/assets/sample_face.jpg` is missing, the test downloads OpenCV's
public `lena.jpg` sample from:

```text
https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg
```

## Error Handling

The app exits non-zero with an actionable message for:

- A missing or busy webcam
- Missing or unreadable image/video input
- A missing Haar cascade XML file
- FER package or model initialization failures
- Empty input streams

## Project Structure

```text
emotion-recognition/
|-- app.py
|-- model_wrapper.py
|-- requirements.txt
|-- utils/
|   |-- __init__.py
|   |-- face_detector.py
|   `-- preprocess.py
|-- tests/
|   |-- assets/
|   |   `-- sample_face.jpg
|   `-- test_pipeline.py
`-- README.md
```
