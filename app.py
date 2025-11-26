import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf
import json
import os

# Load the pre-trained model and class names (local files like in the old code)
model_path = 'rice_disease_model.keras'
class_names_path = 'class_names.json'

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' not found. Please ensure it's in the project directory.")
if not os.path.exists(class_names_path):
    raise FileNotFoundError(f"Class names file '{class_names_path}' not found. Please ensure it's in the project directory.")

model = tf.keras.models.load_model(model_path)
with open(class_names_path, 'r') as f:
    class_names = json.load(f)

# Fertilizer recommendations dictionary (from the old code)
FERTILIZER_RECOMMENDATIONS = {
    "Bacterial leaf blight": "Use copper-based fungicides and apply nitrogen-rich fertilizers like urea.",
    "Brown spot": "Apply potassium and phosphorus fertilizers; avoid excessive nitrogen.",
    "Leaf smut": "Use silicon-based fertilizers and fungicides like tricyclazole."
}

def preprocess(img):
    img = img.convert("RGB").resize((224, 224))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, 0)

def predict(image):
    x = preprocess(image)
    predictions = model.predict(x)[0]
    predicted_class_index = np.argmax(predictions)
    predicted_disease = class_names[predicted_class_index]
    confidence = float(predictions[predicted_class_index])
    
    # Get recommendation
    recommendation = FERTILIZER_RECOMMENDATIONS.get(predicted_disease, "No specific recommendation available.")
    
    return f"Predicted Disease: {predicted_disease}\nConfidence: {confidence:.2%}\nRecommendation: {recommendation}"

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Rice Disease Detector",
    description="Upload a rice leaf image to detect disease and get fertilizer recommendations."
).launch()
