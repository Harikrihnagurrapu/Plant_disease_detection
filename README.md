# Plant Disease Classifier (CNN)

This repository contains code, a training notebook, and a web demo for a convolutional neural network that classifies plant leaf diseases from images. The model was trained with the PlantVillage dataset and a trained model artifact may be available in `app/trained_model/`.

## Project summary

- Task: Multi-class classification of plant leaf diseases from single-image inputs.
- Dataset: PlantVillage (Kaggle: `abdallahalidev/plantvillage-dataset`). The notebook uses color images organized by class.
- Model: Keras Sequential CNN (Conv2D → Pool → Conv2D → Pool → Flatten → Dense(256) → Softmax).

---

## Quick start — run the demo (Windows PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

2. Install the demo dependencies:

```powershell
pip install -r .\app\requirements.txt
```

3. (Optional) Download the trained model into `app/trained_model/` if it is not present:

```powershell
pip install gdown
python .\app\get_model.py
```

4. Start the Flask demo server:

```powershell
python .\app\flask_app.py
```

Open http://127.0.0.1:5000 in your browser and upload a leaf photo to get a prediction.

<!-- Streamlit removed: Demo no longer included -->

---

## Reproduce training (notebook)

Notebook: `model_training_notebook/Plant_Disease_Prediction_CNN_Image_Classifier.ipynb`.

High-level steps:

1. Install additional packages for training and analysis (if needed):

```powershell
pip install kaggle matplotlib jupyter
```

2. Provide Kaggle credentials: place `kaggle.json` at the repo root or configure `~/.kaggle/kaggle.json`.

3. Download the dataset (example):

```powershell
python -c "import json, os; k=json.load(open('kaggle.json')); os.environ['KAGGLE_USERNAME']=k['username']; os.environ['KAGGLE_KEY']=k['key']"
kaggle datasets download -d abdallahalidev/plantvillage-dataset
Expand-Archive -Path plantvillage-dataset.zip -DestinationPath . -Force
```

4. Open the notebook and run cells:

- Key hyperparameters: `img_size = 224`, `batch_size = 32`, `validation_split = 0.2`.
- Data pipeline: `ImageDataGenerator(rescale=1./255, validation_split=0.2)` + `flow_from_directory`.
- Model: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(256, relu) → Dense(num_classes, softmax).
- Compile: `model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])`

5. Save model and class indices:

```python
model.save('plant_disease_prediction_model.h5')
json.dump(class_indices, open('class_indices.json', 'w'))
```

Move `plant_disease_prediction_model.h5` to `app/trained_model/` so the demo can load it.

---

## Deployment & demo details

- Flask demo: `app/flask_app.py` — provides `/` for upload & predict and serves images from `/uploads/<filename>`.
- Model: `app/trained_model/plant_disease_prediction_model.h5`.
- Class mapping: `app/class_indices.json`.

Notes:

- The Flask app uses lazy loading (`load_model()`) to defer heavy imports until first prediction.
- The Flask server is set up for development; use a WSGI server for production.

---

## Repository structure (key files)

- `app/`
  - `flask_app.py` — Flask server and demo UI
  - `get_model.py` — helper to download the model from Google Drive
  - `requirements.txt` — Python dependencies for the demo
  - `trained_model/plant_disease_prediction_model.h5` — trained model artifact
  - `class_indices.json` — mapping index→class name
  - `templates/` and `static/` — HTML and CSS for the web demo
  - `uploads/` — runtime uploads
- `model_training_notebook/Plant_Disease_Prediction_CNN_Image_Classifier.ipynb` — training notebook
- `test_images/` — sample images

---

## Known limitations

- Dataset bias: PlantVillage images are often controlled; model may not generalize to in-field photos.
- Class imbalance: some classes may have fewer examples.
- Inference performance: CPU inference may be slow for large models; consider quantization for mobile.

---

## Suggested next steps

- Use transfer learning (MobileNetV2 / EfficientNet) for improved accuracy and faster training.
- Add stronger augmentations and class-balancing techniques.
- Export training plots and confusion matrix and add them to this README or slides.
- Create a production-ready API and Dockerfile for deployment.
