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
Python · Flask · MediaPipe Pose Landmarker · OpenCV · NumPy · pandas · scikit-learn · HTML + Tailwind CSS · JavaScript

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
ai/silhouette.py     Body outline -> widths at several heights
ai/predict.py        Our trained model: outlines, height, weight, gender -> chest, waist, hips
train_bodym.py       Trains and tests that model (results in models/bodym_accuracy.json)
bodym_download.py    Downloads the BodyM outlines
bodym_features.py    Turns BodyM outlines into data/bodym_*.csv
train_model.py       Our first model, used for comparison: ANSUR II, no outlines
data/ansur2_*.csv    ANSUR II, about 6,000 adults
data/bodym/          BodyM outline pictures: mask = front, mask_left = side
data/bodym_*.csv     Body widths measured from those pictures
ai/sizing.py         Brand size matching (pandas)
data/brand_sizes.csv Brand size charts
templates/           HTML pages
static/capture.js    Camera, live + voice guidance, auto-capture
index.html           Browser version for GitHub Pages: same models, no server needed
static/web_models.js Our trained models running in the browser
export_web_models.py Creates models/web_models.json from the trained models
Dockerfile           Deployment on Hugging Face Spaces
```

## Data credits
- BodyM (Amazon), CC BY-NC 4.0, non-commercial use only: https://registry.opendata.aws/bodym
  Ruiz et al., Human Body Measurement Estimation with Adversarial Augmentation, https://arxiv.org/abs/2210.05667
- ANSUR II: https://www.openlab.psu.edu/ansur2/
