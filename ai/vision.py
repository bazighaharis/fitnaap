"""
FitNaap AI engine.

Two jobs:
1. check_frame()  -> looks at one live camera frame and says what the user should do
                     ("Step back", "Come closer", "Perfect, hold still" ...).
2. measure()      -> takes the final front + side photos and the user's height,
                     and returns shoulder, sleeve, length, chest, waist and hips in inches.

Tools used here:
- OpenCV (cv2)   : reads images, checks brightness, blurs faces
- MediaPipe Pose Landmarker : AI model that finds 33 body points + a body silhouette (mask)
- NumPy          : all the maths (distances, pixel -> inch conversion)
"""

import math
import threading
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

# The AI model file (about 9 MB). Downloaded automatically the first time the app runs.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"


def _load_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(exist_ok=True)
        print("Downloading MediaPipe pose model (first run only)...")
        # Download under a temporary name, so an interrupted download is never used
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        output_segmentation_masks=True,  # body silhouette, used for chest/waist/hips
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


_model = _load_model()
_lock = threading.Lock()  # one image at a time through the model

# MediaPipe body point numbers we use
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

CM_PER_INCH = 2.54


# ---------------------------------------------------------------- helpers

def decode_image(file_bytes):
    """Turn uploaded JPEG bytes into an OpenCV image (kept in memory only).
    Returns None if the bytes are not a readable image."""
    if not file_bytes:
        return None
    array = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def _detect(image):
    """Run MediaPipe on one image -> (33 body points or None, body mask or None)."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with _lock:
        result = _model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return None, None
    mask = None
    if result.segmentation_masks:
        mask = np.squeeze(result.segmentation_masks[0].numpy_view()) > 0.5
    return result.pose_landmarks[0], mask


def _point(landmarks, index, width, height):
    """Body point in pixels."""
    lm = landmarks[index]
    return np.array([lm.x * width, lm.y * height])


def read_body(image):
    """Find the body in a photo. Do this BEFORE blurring, so the outline is exact.
    Returns the body points, outline and image size, or None if nobody is found."""
    landmarks, mask = _detect(image)
    if landmarks is None:
        return None
    height, width = image.shape[:2]
    return {"landmarks": landmarks, "mask": mask, "height": height, "width": width}


def blur_face(image, landmarks):
    """Blur the head area so no face is ever kept, even in memory."""
    h, w = image.shape[:2]
    face_points = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in range(0, 11)])
    x1, y1 = face_points.min(axis=0)
    x2, y2 = face_points.max(axis=0)
    pad = (x2 - x1) * 0.8 + 20
    x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad * 1.3))
    x2, y2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    if x2 > x1 and y2 > y1:
        image[y1:y2, x1:x2] = cv2.GaussianBlur(image[y1:y2, x1:x2], (99, 99), 30)
    return image


# ---------------------------------------------------------------- live guidance

def _touches_edge(mask):
    """(top, bottom): does the body outline reach the top / bottom edge of the image?"""
    # Ignore rows with only a few stray pixels
    rows = np.where(mask.sum(axis=1) >= max(2, mask.shape[1] * 0.01))[0]
    if len(rows) == 0:
        return False, False
    margin = mask.shape[0] * 0.01
    return bool(rows[0] < margin), bool(rows[-1] >= mask.shape[0] - margin)


def check_frame(image, view, body=None):
    """
    Decide if this frame is good enough to take the photo.
    view = "front" or "side". body = result of read_body(), if already known.
    Returns (ok: bool, message: str).
    """
    if image is None:
        return False, "Camera not ready"

    # 1. Light check (OpenCV): average brightness of the frame
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 60:
        return False, "Find more light"

    # 2. Is there a person? (MediaPipe)
    body = body or read_body(image)
    if body is None:
        return False, "I can't see you. Step back so your whole body is in the frame"
    lm, mask = body["landmarks"], body["mask"]

    # 3. Full body visible? head and both feet must be seen
    def seen(*points):
        # True if at least one of these points is clearly inside the frame
        return any(lm[i].visibility > 0.5 and 0.0 < lm[i].y < 1.0 for i in points)

    if view == "front":
        needed = [(NOSE,), (L_ANKLE,), (R_ANKLE,), (L_SHOULDER,), (R_SHOULDER,)]
    else:  # side: either the left or the right side of the body may face the camera
        needed = [tuple(range(11)), (L_ANKLE, R_ANKLE), (L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP)]
    if not all(seen(*group) for group in needed):
        # Say which part is missing, so the user knows what to change
        head_ok = seen(NOSE) if view == "front" else seen(*range(11))
        feet_ok = (seen(L_ANKLE) and seen(R_ANKLE)) if view == "front" else seen(L_ANKLE, R_ANKLE)
        if head_ok and not feet_ok:
            return False, "I can't see your feet. Step back or tilt the camera down"
        if feet_ok and not head_ok:
            return False, "I can't see your head. Step back or tilt the camera up"
        return False, "Step back, show your full body"

    # 4. Distance: how much of the frame height the body fills
    top = lm[NOSE].y
    bottom = max(lm[L_ANKLE].y, lm[R_ANKLE].y)
    body_fill = bottom - top
    if body_fill < 0.55:
        return False, "Come closer"
    if body_fill > 0.85:
        return False, "Step back"

    # The whole outline must be inside the photo: a cut-off head or feet makes
    # the body look shorter, and then every measurement comes out too big
    if mask is not None:
        head_cut, feet_cut = _touches_edge(mask)
        if head_cut and feet_cut:
            return False, "Step back"
        if head_cut:
            return False, "Leave some space above your head"
        if feet_cut:
            return False, "Leave some space below your feet"

    # 5. Centred?
    centre_x = (lm[L_SHOULDER].x + lm[R_SHOULDER].x) / 2
    if centre_x < 0.35:
        return False, "Move a little to your left"
    if centre_x > 0.65:
        return False, "Move a little to your right"

    # 6. Pose for each view
    # Sideways distances are compared with the body's height (nose to ankles), not with
    # the picture width, so phones (tall) and laptop webcams (wide) give the same answer
    def gap(a, b):
        return abs(lm[a].x - lm[b].x) * body["width"] / (body_fill * body["height"])

    shoulder_gap = gap(L_SHOULDER, R_SHOULDER)
    if view == "front":
        if shoulder_gap < 0.14:
            return False, "Face the camera"
        # arms slightly away from the body: wrists outside the hips
        if gap(L_WRIST, L_HIP) < 0.03 or gap(R_WRIST, R_HIP) < 0.03:
            return False, "Keep your arms slightly away from your body"
    else:
        if shoulder_gap > 0.09:
            return False, "Turn sideways fully"

    return True, "Perfect, hold still"


# ---------------------------------------------------------------- measuring

def _body_pixel_height(mask):
    rows = np.where(mask.any(axis=1))[0]
    return (rows.max() - rows.min()) if len(rows) else None


def _width_at(mask, y):
    """How wide the body is (in pixels) on one row of the image, ignoring the arms."""
    y = int(np.clip(y, 0, mask.shape[0] - 1))
    band = mask[max(0, y - 2): y + 3].any(axis=0)
    cols = np.where(band)[0]
    if len(cols) == 0:
        return 0
    # split the row into separate pieces (torso and arms) and keep the widest piece = torso
    pieces = np.split(cols, np.where(np.diff(cols) > 3)[0] + 1)
    return max(len(p) for p in pieces)


def _ellipse_circumference(width, depth):
    """Ramanujan's formula: treat a body slice as an ellipse."""
    a, b = width / 2, depth / 2
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def measure(front, side, height_cm):
    """
    front, side = results of read_body() for the two photos.
    Returns a dict of measurements in inches, or raises ValueError with a message.
    """
    flm, fmask = front["landmarks"], front["mask"]
    slm, smask = side["landmarks"], side["mask"]
    fh, fw = front["height"], front["width"]
    sh = side["height"]
    if fmask is None or smask is None:
        raise ValueError("Could not read your body outline. Please retake the photos.")

    # Scale: user's real height / body height in pixels  -> cm per pixel
    f_px = _body_pixel_height(fmask)
    s_px = _body_pixel_height(smask)
    if not f_px or not s_px:
        raise ValueError("Could not measure your height in the photos.")
    f_scale = height_cm / f_px
    s_scale = height_cm / s_px

    p = lambda i: _point(flm, i, fw, fh)
    dist = lambda a, b: float(np.linalg.norm(p(a) - p(b)))

    # Lengths from body points (front photo)
    shoulder_cm = dist(L_SHOULDER, R_SHOULDER) * f_scale
    sleeve_cm = (dist(R_SHOULDER, R_ELBOW) + dist(R_ELBOW, R_WRIST)) * f_scale
    shoulder_mid = (p(L_SHOULDER) + p(R_SHOULDER)) / 2
    knee_mid = (p(L_KNEE) + p(R_KNEE)) / 2
    length_cm = float(np.linalg.norm(knee_mid - shoulder_mid)) * f_scale  # shoulder to knee

    # Rounds (chest, waist, hips): width from front + depth from side -> ellipse
    def level(lm, h, fraction):
        """A height between shoulders (0.0) and hips (1.0)."""
        s_y = (lm[L_SHOULDER].y + lm[R_SHOULDER].y) / 2 * h
        h_y = (lm[L_HIP].y + lm[R_HIP].y) / 2 * h
        return s_y + (h_y - s_y) * fraction

    rounds = {}
    for name, frac in (("chest", 0.25), ("waist", 0.75), ("hips", 1.0)):
        width_cm = _width_at(fmask, level(flm, fh, frac)) * f_scale
        depth_cm = _width_at(smask, level(slm, sh, frac)) * s_scale
        rounds[name] = _ellipse_circumference(width_cm, depth_cm)

    to_in = lambda cm: round(cm / CM_PER_INCH, 1)
    return {
        "shoulder": to_in(shoulder_cm),
        "sleeve": to_in(sleeve_cm),
        "length": to_in(length_cm),
        "chest": to_in(rounds["chest"]),
        "waist": to_in(rounds["waist"]),
        "hips": to_in(rounds["hips"]),
    }
