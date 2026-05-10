from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image #type:ignore
from tensorflow.keras.applications.efficientnet import preprocess_input #type:ignore

import numpy as np
import os
import csv
from datetime import datetime

# ==========================================
# CREATE FLASK APP
# ==========================================
app = Flask(__name__)

# ==========================================
# CREATE UPLOAD FOLDER
# ==========================================
UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==========================================
# LOAD MODEL
# ==========================================
model = tf.keras.models.load_model("best_model.keras")

# ==========================================
# CLASS NAMES
# ==========================================
class_names = [
    'actinic keratosis',
    'basal cell carcinoma',
    'dermatofibroma',
    'melanoma',
    'nevus',
    'pigmented benign keratosis',
    'seborrheic keratosis',
    'squamous cell carcinoma',
    'vascular lesion'
]

# ==========================================
# SEVERITY + AI SUGGESTIONS
# ==========================================
severity_info = {

    'melanoma': {
        'level': 'HIGH',
        'suggestion': 'Consult a dermatologist immediately. Avoid sun exposure and seek professional diagnosis quickly.'
    },

    'basal cell carcinoma': {
        'level': 'HIGH',
        'suggestion': 'Medical attention is recommended. Early treatment can prevent complications.'
    },

    'squamous cell carcinoma': {
        'level': 'HIGH',
        'suggestion': 'Please consult a skin specialist immediately and avoid self-medication.'
    },

    'actinic keratosis': {
        'level': 'MEDIUM',
        'suggestion': 'Monitor the affected area and consult a dermatologist for proper treatment.'
    },

    'seborrheic keratosis': {
        'level': 'LOW',
        'suggestion': 'Usually non-cancerous. Maintain proper skincare and monitor changes.'
    },

    'pigmented benign keratosis': {
        'level': 'LOW',
        'suggestion': 'Generally harmless. Maintain skin hygiene and regular observation.'
    },

    'nevus': {
        'level': 'LOW',
        'suggestion': 'Common mole detected. Observe for unusual changes in size or color.'
    },

    'vascular lesion': {
        'level': 'LOW',
        'suggestion': 'Usually manageable. Consult a doctor if irritation increases.'
    },

    'dermatofibroma': {
        'level': 'LOW',
        'suggestion': 'Generally harmless. Avoid irritation and monitor skin condition.'
    }
}

# ==========================================
# CSV STORAGE
# ==========================================
csv_file = 'prediction_history.csv'

if not os.path.exists(csv_file):

    with open(csv_file, mode='w', newline='') as file:

        writer = csv.writer(file)

        writer.writerow([
            'Date & Time',
            'Image Name',
            'Prediction',
            'Confidence',
            'Severity',
            'AI Suggestion'
        ])

# ==========================================
# HOME PAGE
# ==========================================
@app.route('/')
def home():
    return render_template('index.html')

# ==========================================
# PREDICTION ROUTE
# ==========================================
@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return render_template(
            'index.html',
            prediction="No image uploaded"
        )

    file = request.files['image']

    if file.filename == '':
        return render_template(
            'index.html',
            prediction="No selected image"
        )

    # ==========================================
    # SAVE IMAGE
    # ==========================================
    filename = file.filename

    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    file.save(filepath)

    # ==========================================
    # LOAD IMAGE
    # ==========================================
    img = image.load_img(
        filepath,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(img_array)

    # ==========================================
    # PREDICTION
    # ==========================================
    prediction = model.predict(img_array)

    predicted_class = class_names[
        np.argmax(prediction)
    ]

    confidence = round(
        np.max(prediction) * 100,
        2
    )

    severity = severity_info[predicted_class]['level']

    suggestion = severity_info[predicted_class]['suggestion']

    # ==========================================
    # SAVE TO CSV
    # ==========================================
    current_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open(csv_file, mode='a', newline='') as file_csv:

        writer = csv.writer(file_csv)

        writer.writerow([
            current_time,
            filename,
            predicted_class,
            f"{confidence}%",
            severity,
            suggestion
        ])

    # ==========================================
    # RETURN RESULT
    # ==========================================
    return render_template(
        'index.html',
        prediction=predicted_class,
        confidence=confidence,
        severity=severity,
        suggestion=suggestion,
        image_path=filepath
    )

# ==========================================
# RUN APP
# ==========================================
if __name__ == '__main__':

    port = int(os.environ.get("PORT", 7860))

    app.run(
        host='0.0.0.0',
        port=port
    )