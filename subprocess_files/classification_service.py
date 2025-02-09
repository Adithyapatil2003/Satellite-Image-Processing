import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ✅ Suppress TensorFlow Warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ✅ Ensure TensorFlow 2.18.0 is installed
if not tf.__version__.startswith("2.18"):
    print(json.dumps({"error": f"Expected TensorFlow 2.18.x but found {tf.__version__}"}))
    sys.exit(1)

# ✅ Load the model **only once at startup**
CLASSIFICATION_MODEL_PATH = "models/model_100_epoch.h5"
if not os.path.exists(CLASSIFICATION_MODEL_PATH):
    print(json.dumps({"error": f"Model file not found at {CLASSIFICATION_MODEL_PATH}"}))
    sys.exit(1)

try:
    print(json.dumps({"status": "Loading Model..."}))
    classification_model = tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH)
    print(json.dumps({"status": "Model Loaded Successfully"}))
except Exception as e:
    print(json.dumps({"error": f"Error Loading Model: {str(e)}"}))
    sys.exit(1)

# ✅ Define class names
class_names = ['Annual_Crop', 'Forest', 'Herbaceous_Vegetation', 'Highway', 'Industrial', 
               'Pasture', 'Permanent_Crop', 'Residential', 'River', 'Sea_Lake']

# ✅ Function to preprocess images
def preprocess_classification_image(img_path, target_size=(64, 64)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize pixel values
    return img_array

# ✅ Function to perform prediction
def predict_classification(img_path):
    img_array = preprocess_classification_image(img_path)
    predictions = classification_model.predict(img_array)

    predicted_class = np.argmax(predictions, axis=1)[0]
    predicted_label = class_names[predicted_class]
    confidence = float(np.max(predictions))

    return {"predicted_class": predicted_label, "confidence": confidence}

# ✅ Run the script when called from Flask (`app.py`)
if __name__ == "__main__":
    img_path = sys.argv[1]  # Get image path from subprocess
    if not os.path.exists(img_path):
        print(json.dumps({"error": "File does not exist"}))
        sys.exit(1)

    result = predict_classification(img_path)
    print(json.dumps(result))  # ✅ Ensure valid JSON output
