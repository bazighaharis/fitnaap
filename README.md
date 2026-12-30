---
title: FitNaap
emoji: 🧵
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# FitNaap: AI clothing measurements

FitNaap measures shoulder, sleeve, length, chest, waist and hips from two photos (front and side).
Live AI guidance (text and voice) tells the user how to stand, and the photo is taken automatically.
Then the user chooses a **darzi measurement chart** or a **brand size recommendation**.
Faces are blurred, photos stay in memory only, and nothing is saved.

## Tools
Python · Flask · MediaPipe Pose Landmarker · OpenCV · NumPy · pandas · HTML + Tailwind CSS · JavaScript

## Run locally
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:7860

## Structure
```
app.py               Flask server: pages + AI endpoints
ai/vision.py         Live checks, face blur, measurements (MediaPipe, OpenCV, NumPy)
ai/sizing.py         Brand size matching (pandas)
data/brand_sizes.csv Brand size charts
templates/           HTML pages
static/capture.js    Camera, live + voice guidance, auto-capture
Dockerfile           Deployment on Hugging Face Spaces
```
