from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)

# Load the trained model (Fix path issue)
MODEL_PATH = "sat/image_classification/model/model_100_epoch.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Define class names
class_names = ['Annual_Crop', 'Forest', 'Herbaceous_Vegetation', 'Highway', 'Industrial', 
               'Pasture', 'Permanent_Crop', 'Residential', 'River', 'Sea_Lake']

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def preprocess_image(img_path, target_size=(64, 64)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    
    print("Processed Image Shape:", img_array.shape)  # Debugging
    
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"})
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Preprocess and predict
    img_array = preprocess_image(filepath)
    predictions = model.predict(img_array)
    
    print("Predictions:", predictions)  # Debugging
    
    predicted_class = np.argmax(predictions, axis=1)[0]
    predicted_label = class_names[predicted_class]
    confidence = float(np.max(predictions))  # Highest probability
    
    return jsonify({"predicted_class": predicted_label, "confidence": confidence})

if __name__ == '__main__':
    app.run(debug=True)
