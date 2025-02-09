from flask import Flask, request, jsonify, render_template
import subprocess
import os
import json
import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt

app = Flask(__name__)

# ✅ Set paths for models, uploads, and results
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static/uploads")
RESULTS_FOLDER = os.path.join(BASE_DIR, "static/results")
MODEL_FOLDER = os.path.join(BASE_DIR, "models/uttarkhand.h5")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULTS_FOLDER"] = RESULTS_FOLDER

# ✅ Home Page
@app.route("/")
def index():
    return render_template("index.html")

# ✅ Land Cover Classification Page
@app.route("/classification", methods=["GET"])
def classification_page():
    return render_template("classification.html")

# ✅ Land Cover Mapping Page
@app.route("/mapping", methods=["GET"])
def mapping_page():
    return render_template("mapping.html")

# ✅ Landslide Detection Page
@app.route("/landslide", methods=["GET"])
def landslide_page():
    return render_template("landslide.html")

# ✅ Classification API
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})

    filename = file.filename
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)
    env_python = os.path.join(BASE_DIR, "env_tf_2.18", "Scripts", "python.exe")
    try:
        # ✅ Run classification in env_classification
        result = subprocess.run(
            [
                env_python,
                os.path.join(BASE_DIR, "subprocess_files/classification_service.py"),
                file_path,
            ],
            capture_output=True,
            text=True,
        )

        print("📊 Subprocess Output:\n", result.stdout)
        print("❌ Subprocess Error:\n", result.stderr)

        if result.returncode != 0:
            return jsonify({"error": "Classification failed", "details": result.stderr})

        # ✅ Extract JSON output
        json_lines = result.stdout.strip().split("\n")
        for line in reversed(json_lines):
            try:
                prediction_result = json.loads(line.strip())
                if "predicted_class" in prediction_result:
                    print("✅ Sending JSON Response:", prediction_result)
                    return jsonify(prediction_result)
            except json.JSONDecodeError:
                continue

        return jsonify({"error": "No valid JSON prediction found in output"})

    except Exception as e:
        return jsonify({"error": "Internal server error", "details": str(e)})

# ✅ Mapping API
@app.route("/mapping", methods=["POST"])
def mapping():
    try:
        image_index = int(request.form["image_index"])
        if image_index < 1 or image_index > 30:
            return jsonify({"error": "Invalid image index"})

        # ✅ Run mapping in env_mapping
        env_python = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")
        result = subprocess.run(
            [
                env_python,
                os.path.join(BASE_DIR, "subprocess_files/mapping_service.py"),
                str(image_index),
            ],
            capture_output=True,
            text=True,
        )

        print("📊 Subprocess Output:", result.stdout)

        if result.returncode != 0:
            return jsonify({"error": "Mapping failed", "details": result.stderr})

        # ✅ Extract output image paths
        output = result.stdout.strip().split("\n")
        selected_image = output[-2].strip().replace("\\", "/")
        output_image = output[-1].strip().replace("\\", "/")

        return render_template("mapping.html", selected_image=selected_image, output_image=output_image)

    except Exception as e:
        return jsonify({"error": "Internal server error", "details": str(e)})

# ✅ Landslide Detection API
@app.route("/landslide-detect", methods=["POST"])
def landslide_detect():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    temp_file = os.path.join(app.config["UPLOAD_FOLDER"], "temp_upload.h5")
    file.save(temp_file)
    with h5py.File(temp_file, 'r') as h5f:
                # Assume the image is stored as a dataset inside the H5 file
                dataset_name = list(h5f.keys())[0]  # Get first dataset name
                img_data = np.array(h5f[dataset_name])  # Convert dataset to numpy array

                # Normalize the image (if needed)
                img_data = (img_data - img_data.min()) / (img_data.max() - img_data.min())  # Normalize to [0,1]

                # Save image as PNG
                img_path = 'static/uploads/output_image.png'
                plt.imsave(img_path, img_data[:, :, :3])
    env_python = os.path.join(BASE_DIR, "env_tf_2.18", "Scripts", "python.exe")
    


    with h5py.File(MODEL_FOLDER, "r") as f:
        print(f.keys())  # Check what’s inside
    try:
        # ✅ Run landslide detection in env_tf_2.12
        result = subprocess.run(
            [
                env_python,
                os.path.join(BASE_DIR, "subprocess_files/landslide_service.py"),
                temp_file,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )

        print("📊 Subprocess Output:\n", result.stdout)
        # print("❌ Subprocess Error:\n", result.stderr)

        if result.returncode != 0:
            return jsonify({"error": "Landslide detection failed", "details": result.stderr})

        # ✅ Extract JSON output
        output = result.stdout.strip().split("\n")
        prediction = output[-2].strip()
        mean_confidence = output[-1].strip()
        print(prediction, mean_confidence)
        return render_template("landslide.html", image_path = img_path, prediction=prediction, mean_confidence=mean_confidence)
        print("🔍 Start Processing Response")
        prediction_result = None
        for line in reversed(json_lines):
            try:
                print(f"📢 Processing line: {line}")
                prediction_result = json.loads(line.strip())  # Convert JSON string to Python dictionary
                break  # Exit loop after the first valid JSON is found
            except json.JSONDecodeError:
                continue  # Ignore invalid JSON lines

        if prediction_result is None:
            return jsonify({"error": "No valid JSON prediction found in output"})

        print(f"✅ Final Prediction Sent: {prediction_result}")

        return jsonify(prediction_result)

    except Exception as e:
        return jsonify({"error": "Internal server error", "details": str(e)})

# ✅ Run Flask App
if __name__ == "__main__":
    app.run(debug=True)
