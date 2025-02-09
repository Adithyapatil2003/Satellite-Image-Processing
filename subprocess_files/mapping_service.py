import os
import sys
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# Ensure TensorFlow 2.12 is being used
assert tf.__version__.startswith("2.12"), f"Expected TensorFlow 2.12.x but found {tf.__version__}"

# Load the model
MAPPING_MODEL_PATH = "models/land_cover_model.h5"
mapping_model = tf.keras.models.load_model(MAPPING_MODEL_PATH)

# Load x_test.npy dataset
X_TEST_PATH = "data/x_test.npy"
x_test = np.load(X_TEST_PATH).astype("float32")  # Shape: (30, 256, 256, 3)

# Function to preprocess input image for mapping
def preprocess_mapping_image(img):
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_NEAREST)
    img = img.astype("float32")
    img = np.expand_dims(img, axis=0)  # Model expects batch
    return img

# Function to process the mask output
def postprocess_mask(mask):
    mask = np.argmax(mask, axis=-1)
    return mask[0]

def predict_mapping(image_index):
    print("Received Image Index:", image_index)  # Debugging

    # Load the original image
    image = x_test[image_index - 1]  # 1-based index
    processed_image = preprocess_mapping_image(image)

    # Perform prediction
    prediction = mapping_model.predict(processed_image)
    segmented_image = postprocess_mask(prediction)

    # Save results
    RESULTS_FOLDER = "static/results"
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    input_img_path = os.path.join(RESULTS_FOLDER, f"input_{image_index}.png")
    output_img_path = os.path.join(RESULTS_FOLDER, f"output_{image_index}.png")

    # Fix: Ensure original image is properly saved
    plt.imsave(input_img_path, image.astype("uint8"))  # Save original image correctly
    plt.imsave(output_img_path, segmented_image, cmap="viridis")  # Save segmented image

    return input_img_path, output_img_path

if __name__ == "__main__":
    image_index = int(sys.argv[1])  # Get image index from subprocess
    print("Processing Image Index:", image_index)  # Debugging
    input_path, output_path = predict_mapping(image_index)
    print(input_path)  # Return original image path
    print(output_path)  # Return segmented image path
