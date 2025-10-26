from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from pathlib import Path
import os
import json
import numpy as np
from PIL import Image

app = Flask(__name__)
BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / 'uploads'
MODEL_PATH = BASE_DIR / 'trained_model' / 'plant_disease_prediction_model.h5'
CLASS_INDICES_PATH = BASE_DIR / 'class_indices.json'

UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)

# Lazy load model to avoid import errors before prediction
model = None
class_indices = json.load(open(CLASS_INDICES_PATH))

def load_model():
    global model
    if model is None:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_PATH))
    return model

def preprocess_image(image_path, target_size=(224,224)):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    filename = None
    top_preds = None
    if request.method == 'POST':
        if 'image' not in request.files:
            return redirect(request.url)
        file = request.files['image']
        if file.filename == '':
            return redirect(request.url)
        filename = secure_filename(file.filename)
        save_path = Path(app.config['UPLOAD_FOLDER']) / filename
        file.save(str(save_path))

        # Load model and predict
        mdl = load_model()
        x = preprocess_image(save_path)
        preds = mdl.predict(x)
        # preds shape: (1, num_classes)
        preds = preds[0]
        # top-3 indices and probabilities
        top_indices = preds.argsort()[-3:][::-1]
        top_preds = [(class_indices.get(str(int(i)), 'Unknown'), float(preds[int(i)])) for i in top_indices]
        # primary prediction (top-1)
        prediction = top_preds[0][0] if top_preds else 'Unknown'

    return render_template('index.html', prediction=prediction, filename=filename, top_preds=top_preds)


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    # serve files from the uploads folder
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
