# ------------------------------------------------------------------------------------------
from flask import Flask, request, jsonify, Response, stream_with_context, send_from_directory, session, redirect, url_for
from flask import send_file, abort
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from numpy import asarray
import pandas as pd
import os
import sys
import shutil
import requests
from functools import wraps
import json
import cv2
import csv
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.image import load_img

# ------------For Mailing Service
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail

#-----------For enviroment variables
from dotenv import load_dotenv
load_dotenv()


#----------For locking and creating Session_ID
import threading
import uuid



# Putting Up the rate limiter
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from datetime import timedelta

#-----------For country specific pipelines
from india import run_india_pipeline
from usa import run_usa_pipeline


ENVIRONMENT = os.getenv("ENVIRONMENT")

app = Flask(__name__, static_folder="static/frontend")
app.secret_key = os.urandom(24)     # session secret

if ENVIRONMENT == "DEBUG":
    CORS(app, supports_credentials=True)


app.config.update(
    SESSION_COOKIE_HTTPONLY=True,   # Prevent JS access
    SESSION_COOKIE_SECURE= (ENVIRONMENT == "PRODUCTION"),     # Only over HTTPS
    SESSION_COOKIE_SAMESITE='Lax',   # Protect against CSRF
    PERMANENT_SESSION_LIFETIME=timedelta(days=7)
)

@app.before_request
def make_session_permanent():
    session.permanent = True


#Initializing the rate limiter
limiter = Limiter(get_remote_address, app=app, default_limits=["100 per minute"])


#------------------------------------------------------------------------------------------

# Google OAuth Config
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USER_INFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
GOOGLE_REDIRECT_URI = f"{os.getenv('BACKEND_URL')}/auth/callback"
GOOGLE_SCOPES = "openid email profile"

# Authentication required decorator
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return jsonify({"error": "Unauthorized"}), 401  # Return JSON instead of redirect
        return func(*args, **kwargs)
    return wrapper


# Folders:
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

OUTPUT_FOLDER = "outputs"
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

RESULTS_FOLDER = "static/results"
app.config["RESULTS_FOLDER"] = RESULTS_FOLDER
os.makedirs(RESULTS_FOLDER, exist_ok=True)

FRONTEND_URL = os.getenv("FRONTEND_URL")


uploaded_files = []
# Global processing lock and session tracker
processing_lock = threading.Lock()
active_sessions = {}



COUNTRY_MODEL_PATH = "model/india/map_classifier.h5"
country_model = tf.keras.models.load_model(COUNTRY_MODEL_PATH)

COUNTRIES = ["india", "usa"]

def preprocess_image(filepath):
    img = load_img(filepath, target_size=(224, 224))
    img = np.asarray(img) / 255
    img_array = np.expand_dims(img, axis=0)
    return img_array

def classify_country(upload_dir):
    predictions = []

    for filename in os.listdir(upload_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            img = preprocess_image(os.path.join(upload_dir, filename))
            pred = country_model.predict(img)[0]
            print(filename, "pred: ", pred)
            country = "India" if pred < 0.5 else "USA"            
            predictions.append(country)

    print(predictions)
    # All images must match
    if len(set(predictions)) == 1:
        print(predictions[0])
        return predictions[0]
    
    return "mixed"


@app.route("/predict", methods=["POST"])
@login_required
@limiter.limit("10 per second")
def predict():
    global uploaded_files
    uploaded_files.clear()

    if "files" not in request.files:
        return jsonify({"error": "No files provided"}), 400

    # Check if number of files is more than 10
    if len(request.files.getlist("files")) > 10:
        return jsonify({"error": "Maximum 10 files allowed"}), 400

    files = request.files.getlist("files")
    if not files or all(file.filename == "" for file in files):
        return jsonify({"error": "No files selected"}), 400
    
   

    # Generate session ID and directories
    session_id = str(uuid.uuid4())
    upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
    os.makedirs(upload_dir, exist_ok=True)
    
    # Save files to session directory in UPLOAD_FOLDER
    for file in files:
        filename = secure_filename(file.filename)
        filepath = os.path.join(upload_dir, filename)
        file.save(filepath)

    # Store uploaded files in the static/results/{session_id} folder
    session_dir = os.path.join(app.config["RESULTS_FOLDER"], session_id)
    os.makedirs(session_dir, exist_ok=True)
    for file in files:
        filename = secure_filename(file.filename)
        filepath = os.path.join(upload_dir, filename)
        shutil.copy(filepath, session_dir)
        uploaded_files.append(filename)



    # Get email from frontend request
    # user_email = request.form.get('email')
    # user_email="rajankhade31@gmail.com"
    # if user_email:
    #         email_path = os.path.join(email_dir, "user_email.txt")
    #         with open(email_path, "w") as f:
    #             f.write(user_email)
    #         print(f"User email saved to {email_path}")
    
    print("Files uploaded successfully:", uploaded_files)  # Debugging
    return jsonify({"message": "Files uploaded successfully", "status": "success", "session_id": session_id}), 200


@app.route("/predict-stream", methods=["GET"])
def predict_stream():

    # Validate session FIRST before starting stream
    session_id = request.args.get("session_id")
    if not session_id:
        return jsonify({"error": "Session ID missing"}), 400

    try:
        # Clean session ID to prevent path traversal
        session_id = secure_filename(session_id)
        upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
        # email_dir = os.path.join(app.config["EMAIL_FOLDER"], session_id)
        
        if not os.path.exists(upload_dir):
            return jsonify({"error": "Invalid session ID"}), 404
        
        country = classify_country(upload_dir)

        if country == "mixed":
            msg = {
                "status": "error",
                "message": "Upload images of ONLY one country"
            }
            return Response(f"data: {json.dumps(msg)}\n\n",
                            mimetype="text/event-stream")

        elif country == "India":
            return run_india_pipeline(upload_dir, session_id, OUTPUT_FOLDER, RESULTS_FOLDER)

        elif country == "USA":
            return run_usa_pipeline(upload_dir, session_id, OUTPUT_FOLDER, RESULTS_FOLDER)

    except Exception as e:
        return jsonify({"error": f"Validation error: {str(e)}"}), 500


#------------------------------------------------------------------------------------------

@app.route("/login")
def login():
    auth_url = (
        f"{GOOGLE_AUTHORIZATION_URL}?response_type=code"
        f"&client_id={GOOGLE_CLIENT_ID}"
        f"&redirect_uri={GOOGLE_REDIRECT_URI}"
        f"&scope={GOOGLE_SCOPES}"
        f"&access_type=offline"
    )
    return redirect(auth_url)


@app.route("/auth/callback")
def auth_callback():
    code = request.args.get("code")
    if code:
        # Exchange code for token
        data = {
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "grant_type": "authorization_code",
        }
        response = requests.post(GOOGLE_TOKEN_URL, data=data)
        token_info = response.json()

        if "access_token" not in token_info:
            return "Login failed", 401

        # Get user info
        headers = {"Authorization": f"Bearer {token_info['access_token']}"}
        user_info = requests.get(GOOGLE_USER_INFO_URL, headers=headers).json()

        # Store user in session
        session["user"] = user_info
        return redirect(FRONTEND_URL)  # Redirect to React frontend

    return "Login failed", 401


@app.route("/logout")
def logout():
    session.clear()
    return "Successfully logged out"

@app.route("/auth/status")
def auth_status():
    if "user" in session:
        user = session["user"]
        print(user)

        # return jsonify({"user": session["user"]})

        return jsonify({
            "user": {
                "name": user.get("name"),
                "picture": user.get("picture")
            }
        })
    return jsonify({"error": "Not logged in"}), 401



@app.route('/static/results/<path:filename>')
def serve_results(filename):
    return send_from_directory('static/results', filename)

# serve sample images
@app.route('/static/sample_images/<path:filename>')
def serve_sample_images(filename):
    return send_from_directory('static/sample_images', filename)

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
@limiter.limit("10 per second")
def serve_react(path):
    # Serve the file if it exists, otherwise return index.html for SPA routes
    full_path = os.path.join(app.static_folder, path)
    if path and os.path.exists(full_path) and os.path.isfile(full_path):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")

#------------------------------------------------------------------------------------------



if __name__ == "__main__":
    app.run(host="0.0.0.0",debug= (ENVIRONMENT == "DEBUG"), use_reloader=False)


