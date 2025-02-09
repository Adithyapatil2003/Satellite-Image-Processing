from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load x_test.npy (Ensure correct path)
X_TEST_PATH = "ll\\lulc_classification\\x_test.npy"
x_test = np.load(X_TEST_PATH).astype("float32")  # Shape: (30, 256, 256, 3)

# Load the trained model
MODEL_PATH = "land_cover_model.h5"  # Ensure this path is correct
model = tf.keras.models.load_model(MODEL_PATH)

UPLOAD_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def preprocess_image(image):
    """ Resize image to (128,128,3) and normalize. """
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_NEAREST)
    image = image.astype("float32")
    image = np.expand_dims(image, axis=0)  # Model expects batch
    return image

def postprocess_mask(mask):
    """ Convert output to uint8 for visualization. """
    mask = np.argmax(mask, axis = -1)
    mask = mask[0]
    print(mask.shape)
    return mask

@app.route("/", methods=["GET", "POST"])
def index():
    selected_image_path = None
    output_image_path = None

    if request.method == "POST":
        image_index = int(request.form["image_index"])  # Get selected index
        if image_index < 1 or image_index > 30:
            return "Invalid image index! Please select from 1 to 30.", 400

        # Load and preprocess the selected image
        image = x_test[image_index - 1]  # 1-based index
        processed_image = preprocess_image(image)

        # Model Prediction
        prediction = model.predict(processed_image)
        segmented_image = postprocess_mask(prediction)

        # Save Original and Output Images
        input_img_path = os.path.join(UPLOAD_FOLDER, f"input_{image_index}.png")
        output_img_path = os.path.join(UPLOAD_FOLDER, f"output_{image_index}.png")
        plt.imsave(input_img_path, image.astype("uint8"))
        plt.imsave(output_img_path, segmented_image, cmap="viridis")

        selected_image_path = input_img_path
        output_image_path = output_img_path

    return render_template("index.html", selected_image=selected_image_path, output_image=output_image_path)

if __name__ == "__main__":
    app.run(debug=True)
