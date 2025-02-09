import sys
import json
import h5py
import numpy as np
import tensorflow as tf
from tensorflow import keras
import os

# ✅ Load the Landslide Detection Model
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/best_model.keras"))

try:
    print("Keras Version:", keras.__version__)
    model = keras.models.load_model(MODEL_PATH, custom_objects={"precision_m": lambda y_true, y_pred: 0, "recall_m": lambda y_true, y_pred: 0, "f1_m": lambda y_true, y_pred: 0})
    print("✅ Model loaded successfully.")
except Exception as e:
    print(json.dumps({"error": f"Failed to load model: {str(e)}"}))
    sys.exit(1)


def load_h5_image(file_path):
    """Load and preprocess HDF5 image for model inference."""
    try:
        with h5py.File(file_path, "r") as hdf:
            print("🔍 Keys in HDF5 file:", list(hdf.keys()))  # Debugging

            if "img" not in hdf:
                raise ValueError("Key 'img' not found in HDF5 file.")

            data = np.array(hdf["img"], dtype=np.float32)
            print(f"📸 Loaded image shape: {data.shape}")

            # Ensure the data has enough channels
            if data.shape[-1] < 6:
                return {"shape": data.shape[-1], "error": "Not enough channels in HDF5 image. At least 8 required."}
            data[np.isnan(data)] = 0.000001 
            # ✅ Compute NDVI (Normalized Difference Vegetation Index)
            # Check if we have at least 8 channels for NDVI
            if data.shape[-1] >= 8:
                data_red = data[:, :, 3]  # RED
                data_nir = data[:, :, 7]  # NIR
                data_ndvi = np.divide((data_nir - data_red), (data_nir + data_red + 1e-7))  # NDVI
            else:
                print("⚠️ NDVI cannot be computed: Not enough channels.")  
                data_ndvi = np.zeros((128, 128))  # Default NDVI to zeros

            # ✅ Normalize midpoints for RGB, slope, and elevation
            mid_rgb = data[:, :, 1:4].max() / 2.0
            mid_slope = data[:, :, 4].max() / 2.0  # Adjusted index for slope
            mid_elevation = data[:, :, 5].max() / 2.0  # Adjusted index for elevation

            # ✅ Preprocess and normalize image with correct shape (128, 128, 6)
            processed_image = np.zeros((128, 128, 6))
            processed_image[:, :, 0] = 1 - data[:, :, 3] / mid_rgb  # RED
            processed_image[:, :, 1] = 1 - data[:, :, 2] / mid_rgb  # GREEN
            processed_image[:, :, 2] = 1 - data[:, :, 1] / mid_rgb  # BLUE
            processed_image[:, :, 3] = data_ndvi  # NDVI
            processed_image[:, :, 4] = 1 - data[:, :, 4] / mid_slope  # SLOPE
            processed_image[:, :, 5] = 1 - data[:, :, 5] / mid_elevation  # ELEVATION

            print("✅ Processed image shape:", processed_image.shape)  # Debugging
            return processed_image  # (1, 128, 128, 6) for model input

    except Exception as e:
        return {"error": f"Error loading HDF5 file: {e}"}


def predict_landslide(image_path):
    """Run landslide detection model."""
   
    image_data = load_h5_image(image_path)
    
    if isinstance(image_data, dict) and "error" in image_data:
        return image_data  # Return error message

    try:
        image_resized = np.expand_dims(image_data, axis=0)  # Reshape for model input

        # Run prediction
        raw_output = model.predict(image_resized)
        print(raw_output)

        # Compute mean confidence
        mean_confidence = float(np.mean(raw_output))
        
        # Classification threshold
        threshold = 0.001  
        prediction_result = "No Landslide" if mean_confidence > threshold else "Landslide"

        output = {
            "prediction": prediction_result,
            "confidence": mean_confidence
        }
        print(output)
        return prediction_result, mean_confidence

    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}


if __name__ == "__main__":
    print("hello")
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No input file provided"}))
        sys.exit(1)

    file_path = sys.argv[1]
    print(file_path)
    
    if not os.path.exists(file_path):
        print(json.dumps({"error": "File not found"}))
        sys.exit(1)

    prediction, mean_confidence = predict_landslide(file_path)
    print(prediction)  # Return JSON output
    print(mean_confidence)  # Return JSON output
