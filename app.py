
import os
import numpy as np
import gradio as gr

from PIL import Image
from tensorflow.keras.models import load_model

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model configuration
MODEL_PATH = os.environ.get(
    "WASTE_MODEL_PATH",
    os.path.join(BASE_DIR, "waste_classifier.keras")
)

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Biological",
    "Glass",
    "Metal",
    "Paper",
    "Plastic"
]

# Load trained model
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. "
        "Please ensure waste_classifier.keras is available."
    )

model = load_model(MODEL_PATH)

print("Waste classification model loaded successfully!")

# Prediction function
def predict_waste(image):

    if image is None:
        return {}

    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    return {
        CLASS_NAMES[i]: float(predictions[i])
        for i in range(len(CLASS_NAMES))
    }


# Gradio interface
demo = gr.Interface(
    fn=predict_waste,

    inputs=gr.Image(
        type="pil",
        label="Upload Waste Image"
    ),

    outputs=gr.Label(
        num_top_classes=5,
        label="Classification Results"
    ),

    title="Smart Waste Classification System",

    description=(
        "Classify waste into Biological, Glass, "
        "Metal, Paper, and Plastic."
    )
)

if __name__ == "__main__":
    demo.launch()
