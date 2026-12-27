# BerryIO: Mulberry Leaf Disease Detection

A web and Android app prototype that screens mulberry leaf photos for disease, estimates how much of the leaf is affected, and suggests treatment.

## Features

- Upload a photo, use the camera, or try a built-in sample leaf
- Checks image quality and rejects photos that don't look like a leaf
- Reports the likely condition: healthy, leaf rust or leaf spot
- Shows a Grad-CAM heatmap of what the model looked at
- Estimates the affected leaf area and severity using OpenCV colour segmentation
- Keeps a separate scan history for each user

## Model and results

The app ships with a trained EfficientNet-B0 (`backend/models/berryio_efficientnet_b0.pth`), fine-tuned on a public mulberry leaf dataset of 1,091 photos (Nahiduzzaman et al., 2023).

On 160 test photos kept out of training, it got **155 right (96.9% accuracy, 0.962 macro-F1)**:

| Class | Precision | Recall | Photos |
|---|---|---|---|
| Disease free | 100% | 100% | 60 |
| Leaf rust | 100% | 92.9% | 70 |
| Leaf spot | 85.7% | 100% | 30 |

Duplicate photos were removed, and runs of consecutive photos were kept in the same split so near-copies don't inflate the score. Full details are in [metrics.json](backend/models/metrics.json).

Known limits:

- All five test mistakes were leaf rust called leaf spot, and the model was over 97% confident each time.
- The test photos come from the same dataset as the training photos. Accuracy on other farms, cameras or leaf types is unknown.
- It only knows these three classes, so it will force any other disease into one of them.
- Affected area and severity are colour-based estimates that haven't been checked against expert measurements.

Treat results as a first check, not a replacement for expert advice.

To retrain, download the dataset and run this from `backend/`:

```bash
../.venv/bin/python train.py "/path/to/Mulberry Data"
```

See the [model guide](backend/README_MODEL_INTEGRATION.md) to use your own weights.

## Tech stack

- **Backend:** Python, FastAPI, OpenCV, PyTorch
- **Frontend:** React, Vite
- **Android:** Capacitor

## Run it locally

You need Python 3 (tested with 3.12) and Node.js 22 or newer.

macOS or Linux:

```bash
git clone https://github.com/Jiviashwin/berryio-leaf-disease-detection.git
cd berryio-leaf-disease-detection
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
npm ci --prefix frontend
.venv/bin/python run.py
```

On Windows, use `.venv\Scripts\python` and `.venv\Scripts\pip` instead.

- Web app: http://localhost:5173
- API docs: http://localhost:8000/docs

## Tests

```bash
cd backend
../.venv/bin/python -m unittest
```

## Security

Passwords are hashed with scrypt, and login tokens are signed with a random key created on first run (or set `BERRYIO_SECRET`). Scans made without signing in are shared by everyone using that server.

Before hosting it publicly, add HTTPS, login rate limits, token expiry and an upload size limit, and remove the open demo accounts (`john` and `sarah`).

## Project structure

```
backend/    FastAPI server, image checks and diagnosis
frontend/   React app, with the Android project in frontend/android
scripts/    Windows helpers for connecting a phone
run.py      Starts the backend and frontend together
```
