# BerryIO: Mulberry Leaf Disease Detection

A web and Android app prototype that screens mulberry leaf photos for disease, estimates how much of the leaf is affected, and suggests treatment.

## Features

- Upload a photo, use the camera, or try a built-in sample leaf
- Checks image quality and rejects photos that don't look like a leaf
- Reports the likely condition: healthy, leaf rust, leaf spot, powdery mildew or bacterial blight
- Estimates the affected leaf area and severity using OpenCV colour segmentation
- Keeps a separate scan history for each user

## Current status

**This repo does not include trained model weights.** Without them, the app runs in demo mode:

- Diagnoses come from colour rules, and the confidence score is partly random.
- The "Grad-CAM" view is a heatmap built from the detected spots, not from a neural network. This is also the case with a trained model loaded.

Don't use the results to make real crop decisions.

To use a trained PyTorch model, put its `.pt` or `.pth` file in `backend/models/` and restart. See the [model integration guide](backend/README_MODEL_INTEGRATION.md). The training notebook is in the same folder.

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

## Security

This is a local demo. The login token secret is in the source code, the demo accounts are open to anyone, and both servers are reachable from your local network. Don't deploy it publicly without fixing these.

## Project structure

```
backend/    FastAPI server, image checks and diagnosis
frontend/   React app, with the Android project in frontend/android
scripts/    Windows helpers for connecting a phone
run.py      Starts the backend and frontend together
```
