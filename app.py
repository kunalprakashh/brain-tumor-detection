import io
import base64
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import normalize

app = Flask(__name__)

INPUT_SIZE = 64
MODEL_PATH = Path("model.h5")

_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH)
    return _model


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
    image_array = np.array(image, dtype=np.float32)
    # Training used cv2 (BGR) passed to PIL as RGB, so channels are BGR-ordered.
    # Reverse channel order here to match what the model was trained on.
    image_array = image_array[:, :, ::-1]
    image_array = np.expand_dims(image_array, axis=0)
    return normalize(image_array, axis=1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        image = Image.open(file.stream)

        # Convert image to base64 to send back for display
        buffered = io.BytesIO()
        image.convert("RGB").save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        if not MODEL_PATH.exists():
            return jsonify({"error": "model.h5 not found. Train the model first by running main.py."}), 500

        model = get_model()
        processed = preprocess_image(image)
        probability = float(model.predict(processed, verbose=0)[0][0])

        if probability >= 0.5:
            label = "Tumor Detected"
            confidence = probability
            result_type = "positive"
        else:
            label = "No Tumor Detected"
            confidence = 1.0 - probability
            result_type = "negative"

        return jsonify({
            "label": label,
            "confidence": round(confidence * 100, 2),
            "raw_probability": round(probability * 100, 2),
            "result_type": result_type,
            "image": img_base64,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
