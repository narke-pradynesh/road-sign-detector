## Road Sign CNN – Pedestrian Crossing, Speed Bump/Breaker, Speed Limit

### Overview
This repository contains a Convolutional Neural Network (CNN) that detects three common road-sign categories:
- Pedestrian Crossing
- Speed Bump / Speed Breaker (treated as a single class)
- Speed Limit

The project includes training notebooks, saved Keras models, sample images, and a simple static web explainer.

### Project Structure
```
Model/
  convolutional_neural_network.ipynb      # Main training/experimentation notebook
  dataset/
    test_set/
      pedestriancrossing/                 # Pedestrian crossing test images
      speedbreaker/                       # Speed bump / speed breaker test images
      speedlimit/                         # Speed limit test images
    single_prediction/                    # Example images for quick inference
      image1.png
      image2.png
      image3.png
  models/                                 # (optional) model artifacts/output
  trafficsignmodels.h5                    # Saved Keras model (primary)
  ts-model.h5                             # Alternative/older saved model

Road Sign CNN - Implementation/
  pbl-model.ipynb                         # Additional/earlier notebook and assets
  trafficsignmodels.h5

pbl-web/                                  # Static visual explainer (no backend)
  index.html
```

### Requirements
- Python 3.9+
- Recommended: virtual environment (venv or conda)

Install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install tensorflow keras numpy opencv-python pillow matplotlib scikit-learn
```

### Dataset and Classes
- Classes used by the model (folder names under `Model/dataset/test_set/`):
  - `pedestriancrossing`
  - `speedbreaker` (aka speed bump)
  - `speedlimit`

Ensure your training/validation splits follow the same class folder names.

### Training
You can train or fine-tune the model using the notebook:
- Open `Model/convolutional_neural_network.ipynb` in Jupyter/VS Code, run all cells, and adjust hyperparameters as needed.
- The notebook expects dataset paths under `Model/dataset/` and will save a trained model to `Model/trafficsignmodels.h5` by default.

### Quick Inference (Python)
Use the saved model to predict a single image:
```python
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Path to saved model
model_path = "Model/trafficsignmodels.h5"
# Example image (you can also try images under Model/dataset/single_prediction/)
image_path = "Model/dataset/single_prediction/image1.png"

# Define class labels in the same order used during training
class_names = ["pedestriancrossing", "speedbreaker", "speedlimit"]

# Load model
model = load_model(model_path)

# Preprocess image (adjust size/normalization to match your training pipeline)
img = cv2.imread(image_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (64, 64))  # change if your model uses a different input size
x = img.astype("float32") / 255.0
x = np.expand_dims(x, axis=0)

# Predict
probs = model.predict(x)[0]
pred_idx = int(np.argmax(probs))
print({
    "prediction": class_names[pred_idx],
    "probabilities": {cls: float(p) for cls, p in zip(class_names, probs)}
})
```

Notes:
- Resize and normalization must match the training pipeline in your notebook. If you trained with a different input resolution or preprocessing, adjust accordingly.
- The `class_names` ordering must match the model’s training label order.

### Testing With Provided Samples
Try the sample images under `Model/dataset/single_prediction/`:
- `image1.png` → expected to be one of: pedestrian crossing, speed bump/breaker, or speed limit
- `image2.png` → same
- `image3.png` → same

Or use the curated test images under:
- `Model/dataset/test_set/pedestriancrossing/`
- `Model/dataset/test_set/speedbreaker/`
- `Model/dataset/test_set/speedlimit/`

### Web Explainer (Optional)
The `pbl-web/` folder contains a static explanation of CNN components used in this project. Open `pbl-web/index.html` in a browser to view the educational content. This is not a live model demo.

### Tips and Troubleshooting
- If you see shape mismatch errors, verify the input size used in preprocessing matches the model’s input layer.
- If predictions are off, check the order of `class_names` and confirm your training/validation label mapping.
- GPU acceleration (TensorFlow with GPU) can significantly speed up training.

### Acknowledgements
- Built with TensorFlow/Keras.
- Sample assets and diagrams included in `pbl-web/` for educational purposes.

### License
Specify your license here (e.g., MIT). If none is provided, all rights reserved by default.
