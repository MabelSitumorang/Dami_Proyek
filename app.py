from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import cv2
import os
import re
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load model ──────────────────────────────────────────────────────────────
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal_weight = alpha * y_true + (1 - alpha) * (1 - y_true)
        return tf.reduce_mean(-focal_weight * (1 - pt) ** gamma * tf.math.log(pt))
    return loss

MODEL_PATH = 'model_DAMI.keras'
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'loss': focal_loss(2.0, 0.25)})
print("✅ Model loaded.")

# ── Constants ────────────────────────────────────────────────────────────────
LABEL_COLS   = ['Masalah_Jantung', 'Infeksi_Paru', 'Cairan_Paru', 'Kerusakan_Paru', 'Normal']
THRESHOLDS   = [0.45, 0.25, 0.35, 0.30, 0.45]
IMG_SIZE     = 224

LABEL_INFO = {
    'Masalah_Jantung': {'en': 'Heart Problem',    'icon': '🫀', 'color': '#E91E63'},
    'Infeksi_Paru':    {'en': 'Lung Infection',   'icon': '🦠', 'color': '#FF5722'},
    'Cairan_Paru':     {'en': 'Pleural Effusion', 'icon': '💧', 'color': '#2196F3'},
    'Kerusakan_Paru':  {'en': 'Lung Damage',      'icon': '🫁', 'color': '#9C27B0'},
    'Normal':          {'en': 'Normal',            'icon': '✅', 'color': '#4CAF50'},
}

# ── Helpers ──────────────────────────────────────────────────────────────────
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img / 255.0
    return np.expand_dims(img.astype(np.float32), axis=0)

def clean_temuan(text):
    if not text:
        return ''
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Validate image
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    temuan = clean_temuan(request.form.get('temuan', ''))

    # Save & preprocess image
    filename  = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    try:
        img_tensor = preprocess_image(save_path)
    except Exception as e:
        return jsonify({'error': f'Image processing failed: {str(e)}'}), 400
    finally:
        if os.path.exists(save_path):
            os.remove(save_path)

    # Predict
    text_tensor = np.array([temuan], dtype=object)
    preds = model.predict({'image_input': img_tensor, 'text_input': text_tensor}, verbose=0)[0]

    results = []
    detected = []
    for i, (label, prob) in enumerate(zip(LABEL_COLS, preds)):
        info      = LABEL_INFO[label]
        is_pos    = float(prob) >= THRESHOLDS[i]
        if is_pos:
            detected.append(label)
        results.append({
            'label':     label,
            'label_en':  info['en'],
            'icon':      info['icon'],
            'color':     info['color'],
            'prob':      round(float(prob) * 100, 1),
            'threshold': round(THRESHOLDS[i] * 100, 1),
            'positive':  is_pos,
        })

    # Sort by probability descending
    results.sort(key=lambda x: x['prob'], reverse=True)

    summary = 'Normal - No significant findings' if detected == ['Normal'] or not detected else \
              f"Detected: {', '.join(LABEL_INFO[d]['en'] for d in detected if d != 'Normal')}"

    return jsonify({'results': results, 'summary': summary, 'detected': detected})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
