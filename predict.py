from pathlib import Path
import sys

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import normalize


INPUT_SIZE = 64
MODEL_PATH = Path("model.h5")


def preprocess_image(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = image.resize((INPUT_SIZE, INPUT_SIZE))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return normalize(image_array, axis=1)


def predict_image(image_path: Path) -> tuple[str, float]:
    model = load_model(MODEL_PATH)
    processed_image = preprocess_image(image_path)
    probability = float(model.predict(processed_image, verbose=0)[0][0])

    if probability >= 0.5:
        return "yes", probability

    return "no", 1.0 - probability


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.h5 not found. Train the model first.")

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        image_path = Path(input("Enter image path: ").strip())

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    label, confidence = predict_image(image_path)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
