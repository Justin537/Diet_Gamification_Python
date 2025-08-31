from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
import io

# Load the TensorFlow model
model = tf.keras.models.load_model("food101_fine_model.keras")

# Load labels (you can update this with your labels.txt or class names list)
with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# Load nutrition data from CSV
df = pd.read_csv("nutrition.csv")
nutrition_dict = df.groupby("label").first().to_dict(orient="index")

# Set up Flask app
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    image_file = request.files['image']
    img = Image.open(image_file.stream).convert("RGB")
    img = img.resize((224, 224))  # Resize to match model input

    # Preprocess the image
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict probabilities for each class
    predictions = model.predict(img_array)

    # Print all predictions to debug
    for i, prob in enumerate(predictions[0]):
        print(f"Class: {class_names[i]}, Confidence: {prob}")

    # Set a threshold for detection
    threshold = 0.3
    detected_foods = []

    # Get top predictions above the threshold
    top_n = 3
    predicted_indices = np.argsort(predictions[0])[::-1][:top_n]
    for index in predicted_indices:
        prob = float(predictions[0][index])
        if prob > threshold:
            label = class_names[index]
            nutrition = nutrition_dict.get(label)

            food_info = {
                "label": label,
                "confidence": prob,
                "nutrition": {
                    "weight": nutrition.get("weight", "Not available"),
                    "calories": nutrition.get("calories", "Not available"),
                    "protein": nutrition.get("protein", "Not available"),
                    "carbohydrates": nutrition.get("carbohydrates", "Not available"),
                    "fats": nutrition.get("fats", "Not available"),
                    "fiber": nutrition.get("fiber", "Not available"),
                    "sugars": nutrition.get("sugars", "Not available"),
                    "sodium": nutrition.get("sodium", "Not available")
                }
            }
            detected_foods.append(food_info)

    if not detected_foods:
        return jsonify({'message': 'No food detected above threshold'}), 200

    return jsonify(detected_foods)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
