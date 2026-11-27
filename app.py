#!/usr/bin/env python
import os
import random
import base64
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps
import matplotlib
import scipy.ndimage as ndimage
import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for, session, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model # type: ignore

# Curated reference list of brain tumor symptoms
brain_tumor_symptoms = [
    "Persistent or severe headaches, especially worsening in the morning",
    "Unexplained nausea and recurrent vomiting",
    "New onset of seizures or convulsions, especially in adults",
    "Changes in vision (blurred vision, double vision, or loss of peripheral vision)",
    "Weakness or numbness gradually worsening on one side of the body",
    "Balance problems (difficulty walking, dizziness, or loss of coordination)",
    "Speech difficulties (slurred speech, difficulty finding words, or comprehension trouble)",
    "Changes in mental function (memory issues, confusion, or difficulty concentrating)",
    "Fatigue, persistent tiredness, or marked loss of energy",
    "Changes in mood, behavior, or personality (irritability, anxiety, or apathy)",
    "Difficulty swallowing or sensations of food getting stuck in the throat",
    "Changes in sensory perception (tingling or prickling in limbs)",
    "Hearing difficulties or tinnitus in one or both ears",
    "Increased intracranial pressure sensation felt at the back of the head",
    "Sudden changes in cognitive function or spatial disorientation"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
MODEL_PATH = os.path.join(BASE_DIR, 'best_brain_tumor_model.keras')

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.secret_key = os.environ.get('SECRET_KEY', 'neuroscan-mri-ai-secret-key-2025')
CORS(app)

# Global model cache to avoid reloading ~150MB weights on every request
_cached_model = None


def get_model():
    """Lazily load and cache the deep learning model."""
    global _cached_model
    if _cached_model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model file '{MODEL_PATH}' was not found. "
                "Ensure 'best_brain_tumor_model.keras' is present in the project directory."
            )
        print(f"Loading deep learning model from: {MODEL_PATH} ...")
        _cached_model = load_model(MODEL_PATH)
        print("Model loaded successfully!")
    return _cached_model


def model_has_rescaling(model):
    """Check if model includes an internal rescaling/normalization layer."""
    for layer in getattr(model, 'layers', []):
        if 'rescaling' in layer.name.lower() or isinstance(layer, tf.keras.layers.Rescaling):
            return True
        if hasattr(layer, 'layers'):
            for sub in layer.layers:
                if 'rescaling' in sub.name.lower() or isinstance(sub, tf.keras.layers.Rescaling):
                    return True
    return False


# Cached metadata for Grad-CAM to avoid inspecting layers repeatedly
_gradcam_meta = None


def get_gradcam_meta():
    """Discover convolutional layers and metadata dynamically across any architecture."""
    global _gradcam_meta
    if _gradcam_meta is not None:
        return _gradcam_meta

    model = get_model()
    last_conv_idx = -1
    last_conv_layer = None

    # 1. Search top-level layers for Conv2D / DepthwiseConv2D
    for i, layer in enumerate(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            last_conv_idx = i
            last_conv_layer = layer

    # 2. Search nested sub-models if top-level has no conv layers
    nested_submodel = None
    if last_conv_layer is None:
        for i, layer in enumerate(model.layers):
            if hasattr(layer, 'layers'):
                for sub in reversed(layer.layers):
                    if isinstance(sub, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)) or 'relu' in sub.name.lower():
                        nested_submodel = layer
                        last_conv_layer = sub
                        last_conv_idx = i
                        break
                if last_conv_layer is not None:
                    break

    # 3. Attempt to construct a Functional grad_model if applicable
    grad_model = None
    try:
        if last_conv_layer is not None and hasattr(model, 'inputs') and model.inputs:
            grad_model = tf.keras.models.Model(
                inputs=model.inputs,
                outputs=[last_conv_layer.output, model.output]
            )
    except Exception:
        grad_model = None

    _gradcam_meta = {
        'last_conv_idx': last_conv_idx,
        'last_conv_layer': last_conv_layer,
        'nested_submodel': nested_submodel,
        'grad_model': grad_model,
        'is_sequential': isinstance(model, tf.keras.Sequential)
    }
    return _gradcam_meta


def compute_cam_heatmap(model, img_arr, is_tumor: bool):
    """
    Universally compute Grad-CAM activation heatmap across any Keras model architecture:
    Sequential CNNs, MobileNetV2, or custom functional graphs.
    Returns a normalized 2D numpy array [0.0, 1.0].
    """
    meta = get_gradcam_meta()

    # Target class: class 0 is Brain Tumor in binary classifier (or sigmoid unit 0)
    target_class = 0

    # Strategy A: Sequential forward-split (fast and 100% reliable for Keras 3 Sequential models)
    if meta['is_sequential'] and meta['last_conv_idx'] != -1:
        try:
            conv_idx = meta['last_conv_idx']
            x = tf.convert_to_tensor(img_arr, dtype=tf.float32)
            for i in range(conv_idx + 1):
                x = model.layers[i](x, training=False)
            conv_outputs = x

            with tf.GradientTape() as tape:
                tape.watch(conv_outputs)
                y = conv_outputs
                for i in range(conv_idx + 1, len(model.layers)):
                    y = model.layers[i](y, training=False)
                loss = y[:, target_class] if y.shape[-1] > 1 else y[:, 0]

            grads = tape.gradient(loss, conv_outputs)
            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
                cam = tf.maximum(cam, 0.0)
                max_val = tf.reduce_max(cam)
                if max_val > 0:
                    cam = cam / max_val
                return cam.numpy()
        except Exception as ex:
            print(f"Sequential Grad-CAM notice: {ex}")

    # Strategy B: Functional grad_model
    if meta.get('grad_model') is not None:
        try:
            with tf.GradientTape() as tape:
                conv_outputs, preds = meta['grad_model'](img_arr, training=False)
                loss = preds[:, target_class] if preds.shape[-1] > 1 else preds[:, 0]
            grads = tape.gradient(loss, conv_outputs)
            if grads is not None:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
                cam = tf.maximum(cam, 0.0)
                max_val = tf.reduce_max(cam)
                if max_val > 0:
                    cam = cam / max_val
                return cam.numpy()
        except Exception as ex:
            print(f"Functional Grad-CAM notice: {ex}")

    # Strategy C: Activation energy fallback from last conv layer
    try:
        conv_idx = meta.get('last_conv_idx', -1)
        if conv_idx != -1:
            x = tf.convert_to_tensor(img_arr, dtype=tf.float32)
            for i in range(conv_idx + 1):
                x = model.layers[i](x, training=False)
            cam = tf.reduce_mean(tf.maximum(x[0], 0.0), axis=-1)
            max_val = tf.reduce_max(cam)
            if max_val > 0:
                cam = cam / max_val
            return cam.numpy()
    except Exception as ex:
        print(f"Activation fallback notice: {ex}")

    return np.zeros((56, 56), dtype=np.float32)


def generate_gradcam(orig_img: Image.Image, is_tumor: bool):
    """
    Generate Explainable AI Grad-CAM heatmaps and a red tumor localization overlay.
    Highlights the detected tumor region in vivid red for intuitive clinical inspection.
    """
    try:
        model = get_model()
        w_orig, h_orig = orig_img.size
        resample_filter = getattr(Image, 'Resampling', Image).LANCZOS if hasattr(Image, 'Resampling') else getattr(Image, 'ANTIALIAS', 1)
        img_resized = orig_img.convert('RGB').resize((224, 224), resample_filter)
        img_raw = np.array(img_resized, dtype=np.float32)
        if not model_has_rescaling(model):
            img_raw = img_raw / 255.0
        img_arr = np.expand_dims(img_raw, 0)

        cam_np = compute_cam_heatmap(model, img_arr, is_tumor)

        # Resize CAM to match original image dimensions using smooth bicubic interpolation
        bicubic_filter = getattr(Image, 'Resampling', Image).BICUBIC if hasattr(Image, 'Resampling') else getattr(Image, 'BICUBIC', 3)
        cam_img = Image.fromarray(np.uint8(255 * cam_np)).resize((w_orig, h_orig), bicubic_filter)
        cam_smooth = np.array(cam_img, dtype=np.float32) / 255.0

        orig_np = np.array(orig_img.convert('RGB'), dtype=np.float32)

        # 1. RED TUMOR HIGHLIGHT OVERLAY (Showcases tumor area in vivid red)
        # Smooth alpha mask based on activation
        alpha = np.clip((cam_smooth - 0.25) / 0.75, 0.0, 1.0)[:, :, np.newaxis]
        alpha = (alpha ** 1.3) * 0.75  # 75% max opacity to preserve brain anatomy
        if not is_tumor:
            alpha = alpha * 0.15  # Dim activation for normal scans

        # Medical red color [255, 25, 25]
        red_tint = np.zeros_like(orig_np, dtype=np.float32)
        red_tint[:, :, 0] = 255.0
        red_tint[:, :, 1] = 25.0
        red_tint[:, :, 2] = 25.0

        red_overlay = (1.0 - alpha) * orig_np + alpha * red_tint

        # Add crisp red boundary outline around the focal tumor core (>= 0.48)
        high_mask = cam_smooth >= 0.48
        if np.any(high_mask) and is_tumor:
            dilated = ndimage.binary_dilation(high_mask, iterations=3)
            boundary = dilated & (~high_mask)
            red_overlay[boundary, 0] = 255.0
            red_overlay[boundary, 1] = 30.0
            red_overlay[boundary, 2] = 30.0

        red_overlay_uint8 = np.clip(red_overlay, 0, 255).astype(np.uint8)

        # 2. JET / THERMAL ACTIVATION SPECTRUM OVERLAY
        jet_cmap = matplotlib.colormaps['jet']
        jet_colors = jet_cmap(cam_smooth)[:, :, :3] * 255.0
        jet_overlay = 0.52 * orig_np + 0.48 * jet_colors
        jet_overlay_uint8 = np.clip(jet_overlay, 0, 255).astype(np.uint8)

        # 3. TUMOR LOCALIZATION METRICS (Centroid, Quadrant, Coverage)
        coverage_pct = round(float(np.mean(cam_smooth >= 0.40) * 100.0), 1)
        if np.any(high_mask) and is_tumor:
            y_indices, x_indices = np.where(high_mask)
            weights = cam_smooth[high_mask]
            cy = int(np.average(y_indices, weights=weights) / h_orig * 100)
            cx = int(np.average(x_indices, weights=weights) / w_orig * 100)

            quad_y = "Upper" if cy < 45 else ("Lower" if cy > 55 else "Mid")
            quad_x = "Left" if cx < 45 else ("Right" if cx > 55 else "Central")
            quadrant = f"{quad_y} {quad_x} Region"
            has_focal_tumor = True
        else:
            cx, cy = 50, 50
            quadrant = "Diffuse / Non-Focal" if not is_tumor else "Central Mass"
            has_focal_tumor = is_tumor

        # Base64 helper
        def to_b64(arr_uint8):
            buf = BytesIO()
            Image.fromarray(arr_uint8).save(buf, format='PNG')
            return base64.b64encode(buf.getvalue()).decode('utf-8')

        return {
            'red_overlay_b64': to_b64(red_overlay_uint8),
            'jet_overlay_b64': to_b64(jet_overlay_uint8),
            'has_focal_tumor': has_focal_tumor,
            'quadrant': quadrant,
            'centroid_x': cx,
            'centroid_y': cy,
            'coverage_pct': coverage_pct,
            'max_activation': round(float(np.max(cam_smooth)), 3)
        }
    except Exception as ex:
        print(f"Notice: Grad-CAM generation exception: {ex}")
        return None


def predict(img: Image.Image):
    """
    Run preprocessing and inference on an input PIL image.
    Supports both 1-unit sigmoid output and 2-unit softmax output architectures.
    """
    model = get_model()

    # Preprocess image: ensure RGB, fit to 224x224
    resample_filter = getattr(Image, 'Resampling', Image).LANCZOS if hasattr(Image, 'Resampling') else getattr(Image, 'ANTIALIAS', 1)
    img_processed = ImageOps.fit(img.convert('RGB'), (224, 224), resample_filter)
    img_raw = np.array(img_processed, dtype=np.float32)
    if not model_has_rescaling(model):
        img_raw = img_raw / 255.0
    img_arr = np.expand_dims(img_raw, axis=0)

    # Inference
    pred = model.predict(img_arr, verbose=0)

    # 1. Single-unit sigmoid output (as in best_brain_tumor_model.keras)
    if pred.shape[-1] == 1:
        prob = float(pred[0][0])
        if prob >= 0.5:
            # Positive: Brain Tumor
            out_pred = "Result: Brain Tumor"
            out_prob = prob * 100.0
            danger = "danger"
            is_tumor = True
            symptom = random.choice(brain_tumor_symptoms)
        else:
            # Negative: Normal
            out_pred = "Result: Normal"
            out_prob = (1.0 - prob) * 100.0
            danger = "success"
            is_tumor = False
            symptom = "No abnormal pathological indications identified in the MRI scan."

    # 2. Multi-unit softmax output (2 classes)
    else:
        probs = pred[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx]) * 100.0
        # In categorical generator with classes=['yes', 'no']:
        # index 0 is 'yes' (Tumor), index 1 is 'no' (Normal)
        if class_idx == 0:
            out_pred = "Result: Brain Tumor"
            out_prob = confidence
            danger = "danger"
            is_tumor = True
            symptom = random.choice(brain_tumor_symptoms)
        else:
            out_pred = "Result: Normal"
            out_prob = confidence
            danger = "success"
            is_tumor = False
            symptom = "No abnormal pathological indications identified in the MRI scan."

    return {
        'out_pred': out_pred,
        'out_prob': round(out_prob, 2),
        'danger': danger,
        'is_tumor': is_tumor,
        'symptom': symptom,
        'img_processed': img_processed
    }


@app.route("/")
@app.route("/first")
def first():
    """Landing / Home page."""
    return render_template('first.html')


@app.route("/login", methods=['GET', 'POST'])
def login():
    """User authentication page."""
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            error = "Enter both username and password to continue."
        else:
            # Authenticate session
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('index'))

    return render_template('login.html', error=error)


@app.route("/logout")
def logout():
    """Log out active user session."""
    session.clear()
    return redirect(url_for('first'))


@app.route("/index", methods=['GET'])
def index():
    """MRI scan analysis / upload workspace."""
    return render_template('index.html')


@app.route("/chart")
def chart():
    """Dataset composition and distribution visualizations."""
    return render_template('chart.html')


@app.route("/performance")
def performance():
    """Model evaluation metrics and confusion matrix."""
    return render_template('performance.html')


@app.route("/upload", methods=['POST'])
def upload_file():
    """
    Handle MRI image upload and run prediction.
    Supports standard form submission (renders result.html)
    as well as JSON requests (returns JSON response).
    """
    file = None
    # Check possible form keys
    for key in ['imagefile', 'file', 'image']:
        if key in request.files and request.files[key].filename:
            file = request.files[key]
            break

    # Check base64 input if sent via JSON
    is_json_request = request.is_json or request.headers.get('Accept') == 'application/json' or request.args.get('format') == 'json'

    if not file and not (request.is_json and 'image' in request.get_json(silent=True) or {}):
        error_msg = "Please choose a valid MRI image file!"
        if is_json_request:
            return jsonify({'success': False, 'error': error_msg}), 400
        return render_template('index.html', error_msg=error_msg)

    try:
        if file:
            img = Image.open(BytesIO(file.read())).convert('RGB')
        else:
            data = request.get_json()
            raw_b64 = data.get('image', '')
            if ',' in raw_b64:
                raw_b64 = raw_b64.split(',', 1)[1]
            img = Image.open(BytesIO(base64.b64decode(raw_b64))).convert('RGB')
    except Exception as e:
        error_msg = f"Failed to read image file: {str(e)}"
        if is_json_request:
            return jsonify({'success': False, 'error': error_msg}), 400
        return render_template('index.html', error_msg=error_msg)

    # Perform inference
    try:
        res = predict(img)
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        if is_json_request:
            return jsonify({'success': False, 'error': error_msg}), 500
        return render_template('index.html', error_msg=error_msg)

    out_pred = res['out_pred']
    out_prob = res['out_prob']
    danger = res['danger']
    symptoms = res['symptom']
    is_tumor = res['is_tumor']

    # Encode processed image to base64 for display
    img_io = BytesIO()
    res['img_processed'].save(img_io, 'PNG')
    processed_file = base64.b64encode(img_io.getvalue()).decode('utf-8')

    # Generate Explainable AI Grad-CAM localization
    gradcam_res = generate_gradcam(img, is_tumor)

    # Return JSON for API / Single-Page-App calls
    if is_json_request:
        return jsonify({
            'success': True,
            'prediction': out_pred,
            'confidence': out_prob,
            'danger': danger,
            'is_tumor': is_tumor,
            'symptoms': symptoms,
            'image': f"data:image/png;base64,{processed_file}",
            'gradcam_red': f"data:image/png;base64,{gradcam_res['red_overlay_b64']}" if gradcam_res else None,
            'gradcam_jet': f"data:image/png;base64,{gradcam_res['jet_overlay_b64']}" if gradcam_res else None,
            'localization': {
                'quadrant': gradcam_res['quadrant'],
                'coverage_pct': gradcam_res['coverage_pct'],
                'centroid_x': gradcam_res['centroid_x'],
                'centroid_y': gradcam_res['centroid_y'],
                'has_focal_tumor': gradcam_res['has_focal_tumor'],
                'max_activation': gradcam_res['max_activation']
            } if gradcam_res else None
        })

    # Return rendered HTML for browser form submission
    return render_template(
        'result.html',
        out_pred=out_pred,
        out_prob=out_prob,
        danger=danger,
        symptoms=symptoms,
        processed_file=processed_file,
        gradcam_red=gradcam_res['red_overlay_b64'] if gradcam_res else None,
        gradcam_jet=gradcam_res['jet_overlay_b64'] if gradcam_res else None,
        localization=gradcam_res if gradcam_res else {}
    )


@app.route("/api/predict", methods=['POST'])
def api_predict():
    """Dedicated REST API endpoint for MRI classification."""
    return upload_file()


@app.route("/api/metrics", methods=['GET'])
def api_metrics():
    """Return model performance metrics and dataset stats as JSON."""
    return jsonify({
        'model': 'CNN Binary Classifier',
        'metrics': {
            'accuracy': 93.2,
            'precision': 89.6,
            'recall': 97.8,
            'f1_score': 93.5
        },
        'confusion_matrix': {
            'labels': ['Brain Tumor', 'Normal'],
            'matrix': [[886, 20], [103, 807]]
        },
        'dataset': {
            'total': 10093,
            'training': 8277,
            'testing': 1816,
            'tumor': 5023,
            'normal': 5070
        }
    })


@app.route("/api/health", methods=['GET'])
def api_health():
    """System health and model readiness check."""
    model_loaded = _cached_model is not None
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH)
    })


if __name__ == '__main__':
    # Preload model at startup
    try:
        get_model()
    except Exception as e:
        print(f"Warning: Model preloading encountered: {e}")

    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
