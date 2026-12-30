"""
FitNaap web app (Flask).

Pages:   /            welcome + name
         /tips        instructions + "Ready? Let's Naap" button
         /scale       enter height, weight and gender
         /capture     camera with live AI guidance (front, then side)
         /results     measurements + choose Darzi chart or Brand size
         /darzi       printable measurement chart for the darzi
         /brand       brand size recommendation
API:     /api/check   one live frame  -> instruction for the user
         /api/capture final photo     -> kept in memory only
         /api/measure both photos     -> measurements (photos deleted)
"""

import os
import secrets
import threading
import time

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from ai import predict, sizing, vision

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(16))
# On Hugging Face (HTTPS), allow the app to work inside the Space page frame too
if os.environ.get("SPACE_ID"):
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # reject uploads over 5 MB

# Photos live here in memory only, never on disk. Cleared right after measuring,
# or after PHOTO_TTL seconds if the user leaves before finishing.
PHOTOS = {}
PHOTO_TTL = 5 * 60


def _expire_photos(uid):
    """Delete this user's photos unless a newer one was taken in the meantime."""
    entry = PHOTOS.get(uid)
    if entry and time.monotonic() >= entry["expires"]:
        PHOTOS.pop(uid, None)


def _user_id():
    if "uid" not in session:
        session["uid"] = secrets.token_hex(8)
    return session["uid"]


# ---------------------------------------------------------------- pages

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        session["name"] = request.form.get("name", "").strip()[:30] or "Friend"
        return redirect(url_for("tips"))
    return render_template("welcome.html")


@app.route("/tips")
def tips():
    return render_template("index.html", name=session.get("name", "Friend"))


@app.route("/scale", methods=["GET", "POST"])
def scale():
    if request.method == "POST":
        try:
            if request.form.get("unit") == "cm":
                height_cm = float(request.form["cm"])
            else:
                height_cm = (float(request.form["ft"]) * 12 + float(request.form.get("inch") or 0)) * 2.54
            if not 100 <= height_cm <= 230:
                raise ValueError
        except (ValueError, KeyError):
            return render_template("scale.html", error="Please enter a valid height.")
        try:
            weight_kg = float(request.form["weight"])
            if not 30 <= weight_kg <= 200:
                raise ValueError
        except (ValueError, KeyError):
            return render_template("scale.html", error="Please enter a valid weight in kg.")
        if request.form.get("gender") not in ("male", "female"):
            return render_template("scale.html", error="Please choose male or female.")
        session["height_cm"] = round(height_cm, 1)
        session["weight_kg"] = round(weight_kg, 1)
        session["gender"] = request.form["gender"]
        return redirect(url_for("capture"))
    return render_template("scale.html", error=None)


@app.route("/capture")
def capture():
    if "height_cm" not in session or "weight_kg" not in session:
        return redirect(url_for("scale"))
    _user_id()
    return render_template("capture.html", name=session.get("name", "Friend"))


@app.route("/results")
def results():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
    model = session["model"]
    return render_template("results.html", m=predict.final_sizes(m, model), camera=m, model=model,
                           first=session["first_model"], name=session.get("name", "Friend"))


@app.route("/darzi")
def darzi():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
    return render_template("darzi.html", m=predict.final_sizes(m, session["model"]),name=session.get("name", "Friend"))


@app.route("/brand", methods=["GET", "POST"])
def brand():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
    m = predict.final_sizes(m, session["model"])
    choice = request.form.get("brand")
    size, note = sizing.recommend(choice, m["chest"]) if choice else (None, None)
    return render_template("brand.html", m=m, brands=sizing.brands(), choice=choice, size=size, note=note)


# ---------------------------------------------------------------- AI endpoints

@app.post("/api/check")
def api_check():
    image = vision.decode_image(request.files["frame"].read())
    ok, message = vision.check_frame(image, request.form.get("view", "front"))
    return jsonify(ok=ok, message=message)


@app.post("/api/capture")
def api_capture():
    view = request.form.get("view", "front")
    if view not in ("front", "side"):
        return jsonify(ok=False, message="Unknown photo type"), 400
    image = vision.decode_image(request.files["photo"].read())
    if image is None:
        return jsonify(ok=False, message="Could not read the photo")

    # Read the body from the sharp photo, and check it again: the user may have
    # moved during the countdown. Only then blur the face.
    body = vision.read_body(image)
    if body is None:
        return jsonify(ok=False, message="I lost you, please stand in the frame again")
    ok, message = vision.check_frame(image, view, body)
    if not ok:
        return jsonify(ok=False, message=message)

    uid = _user_id()
    entry = PHOTOS.setdefault(uid, {})
    entry["expires"] = time.monotonic() + PHOTO_TTL
    entry[view] = {"photo": vision.blur_face(image, body["landmarks"]), "body": body}
    timer = threading.Timer(PHOTO_TTL + 1, _expire_photos, args=(uid,))
    timer.daemon = True
    timer.start()
    return jsonify(ok=True)


@app.post("/api/measure")
def api_measure():
    photos = PHOTOS.pop(_user_id(), {})  # remove photos from memory right away
    if "height_cm" not in session or "weight_kg" not in session:
        return jsonify(ok=False, message="Please enter your height and weight first.")
    if "front" not in photos or "side" not in photos:
        return jsonify(ok=False, message="Both photos are needed. Please start again.")
    try:
        measurements = vision.measure(
            photos["front"]["body"], photos["side"]["body"], session["height_cm"])
        session["measurements"] = measurements
        # Our own trained model; the results page also shows the camera's numbers to compare
        session["model"] = predict.estimate(
            photos["front"]["body"]["mask"], photos["side"]["body"]["mask"],
            session["height_cm"], session["weight_kg"], session["gender"])
        session["first_model"] = predict.first_model(
            session["height_cm"], session["weight_kg"], session["gender"])
    except ValueError as err:
        return jsonify(ok=False, message=str(err))
    finally:
        photos.clear()
    return jsonify(ok=True, next=url_for("results"))


if __name__ == "__main__":
    # Local: http://127.0.0.1:7860   Hugging Face: uses the same port
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), threaded=True)
