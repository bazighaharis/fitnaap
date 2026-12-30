"""
FitNaap web app (Flask).

Pages:   /            welcome + name
         /tips        instructions + "Ready? Let's Naap" button
         /scale       enter height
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

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from ai import sizing, vision

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(16))
# On Hugging Face (HTTPS), allow the app to work inside the Space page frame too
if os.environ.get("SPACE_ID"):
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True)

# Photos live here in memory only, never on disk. Cleared right after measuring.
PHOTOS = {}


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
    error = None
    if request.method == "POST":
        try:
            if request.form.get("unit") == "cm":
                height_cm = float(request.form["cm"])
            else:
                height_cm = (float(request.form["ft"]) * 12 + float(request.form.get("inch") or 0)) * 2.54
            if not 100 <= height_cm <= 230:
                raise ValueError
            session["height_cm"] = round(height_cm, 1)
            return redirect(url_for("capture"))
        except (ValueError, KeyError):
            error = "Please enter a valid height."
    return render_template("scale.html", error=error)


@app.route("/capture")
def capture():
    if "height_cm" not in session:
        return redirect(url_for("scale"))
    _user_id()
    return render_template("capture.html", name=session.get("name", "Friend"))


@app.route("/results")
def results():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
    return render_template("results.html", m=m, name=session.get("name", "Friend"))


@app.route("/darzi")
def darzi():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
    return render_template("darzi.html", m=m, name=session.get("name", "Friend"))


@app.route("/brand", methods=["GET", "POST"])
def brand():
    m = session.get("measurements")
    if not m:
        return redirect(url_for("home"))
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
    image = vision.decode_image(request.files["photo"].read())
    if not vision.has_body(image):
        return jsonify(ok=False, message="I lost you, please stand in the frame again")
    PHOTOS.setdefault(_user_id(), {})[view] = vision.blur_face(image)
    return jsonify(ok=True)


@app.post("/api/measure")
def api_measure():
    photos = PHOTOS.pop(_user_id(), {})  # remove photos from memory right away
    if "front" not in photos or "side" not in photos:
        return jsonify(ok=False, message="Both photos are needed. Please start again.")
    try:
        session["measurements"] = vision.measure(photos["front"], photos["side"], session["height_cm"])
    except ValueError as err:
        return jsonify(ok=False, message=str(err))
    finally:
        photos.clear()
    return jsonify(ok=True, next=url_for("results"))


if __name__ == "__main__":
    # Local: http://127.0.0.1:7860   Hugging Face: uses the same port
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), threaded=True)
