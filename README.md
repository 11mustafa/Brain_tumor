# NeuroScan AI - Brain MRI Deep Learning Classification & Explainable AI Platform

**NeuroScan AI** is an end-to-end deep learning medical imaging platform designed for classifying Brain MRI scans into **Brain Tumor** or **Normal** categories with high diagnostic sensitivity and clinical interpretability.

The platform combines a trained deep **Convolutional Neural Network (CNN)** built with TensorFlow/Keras, Explainable AI via **Grad-CAM Red Tumor Localization**, a Flask medical HUD web application, a modern React/TypeScript dashboard, and REST API endpoints.

---

## 🌟 Key Features

### 1. Deep Learning Classification Engine
- **Custom Deep CNN Architecture (`Brain_Tumor_CNN`)**:
  - In-model preprocessing with internal rescaling ($1/255$), random horizontal flips, and rotation data augmentation.
  - 4 convolutional feature extraction blocks with max-pooling (`conv2d_1` through `conv2d_last`).
  - Dense classification head with dropout regularization ($0.4$) and softmax output.
  - Optimized weights stored in `best_brain_tumor_model.keras` (~57 MB).
- **High Sensitivity for Clinical Screening**:
  - **Accuracy**: **92.57%** (overall test accuracy across balanced classes)
  - **Recall / Sensitivity**: **96.70%** (exceptionally high tumor detection rate, minimizing false negatives)
  - **Precision**: **89.34%** (reliable positive predictive value)
  - **F1-Score**: **92.88%** (balanced harmonic score)

### 2. Explainable AI (Grad-CAM) & Red Tumor Localization
- **Dynamic Layer Discovery**: Dynamically resolves feature maps from the final convolutional layer (`conv2d_last`) across both custom sequential and functional architectures.
- **Red Tumor Focus Overlay**: Backpropagates class gradients directly to the tumor feature maps, rendering the tumor region in **vivid red with a highlighted boundary contour** for immediate visual identification.
- **Thermal Heatmap (Jet Spectrum)**: Provides a full continuous activation gradient spectrum.
- **Interactive Multi-View Switcher**: Instant switching between **Tumor Focus (Red)**, **Heatmap Spectrum (Thermal Jet)**, and **Original MRI Scan**.
- **Spatial Diagnostics**:
  - Focal anatomical quadrant identification (e.g. *Upper Central Region*, *Upper Left Region*).
  - Estimated lesion scan coverage area percentage (`coverage_pct`).
  - Centroid coordinates (`centroid_x`, `centroid_y`) and peak activation intensity.
  - Clinical reference symptom mapping based on tumor presence and severity.

### 3. Dual UI Frontend & HUD Interfaces
- **Flask Jinja2 Medical HUD Platform**:
  - **Home / Hero (`/` or `/first`)**: Medical imaging intelligence introduction.
  - **Authentication (`/login`)**: Secure session workspace access.
  - **Diagnostic Workspace (`/index`)**: Drag-and-drop MRI upload with laser scanner animation and preview.
  - **Diagnostic Report (`/upload`)**: Full report with animated SVG confidence gauge, Grad-CAM multi-view viewer, spatial lesion metrics, and associated symptoms.
  - **Model Performance (`/performance`)**: Interactive Confusion Matrix and transparent metric cards.
  - **Dataset Intelligence (`/chart`)**: Composition analysis and interactive donut distribution chart.
- **React + TypeScript SPA (`tamplete/`)**:
  - Modern frontend built with React 18, Vite, TypeScript, and Tailwind CSS.
  - Live API integration with real-time prediction and interactive Grad-CAM switching.

### 4. Production-Ready REST API
- `POST /api/predict`: Accepts multipart file uploads or JSON base64 payloads; returns classification diagnosis, confidence percentage, Grad-CAM overlays (base64 PNG), spatial localization metrics, and symptoms.
- `GET /api/metrics`: Serves model evaluation scores, confusion matrix, and dataset breakdown in JSON format.
- `GET /api/health`: Health status and model readiness probe.

---

## 📊 Dataset Intelligence

The model is trained and evaluated on an extensive, balanced Brain MRI dataset containing **10,093 total scans**:

| Partition | Total Scans | Brain Tumor (Positive) | Normal (Negative) | Ratio |
|---|---|---|---|---|
| **Training Set** | 8,277 | 4,125 | 4,152 | ~49.8% / 50.2% |
| **Testing Set** | 1,816 | 898 | 918 | ~49.5% / 50.5% |
| **Total Dataset** | **10,093** | **5,023 (49.8%)** | **5,070 (50.2%)** | **Balanced** |

Dataset storage structure:
```text
upload/
├── Dataset/
│   └── Dataset/
│       ├── Training/
│       │   ├── tumor/         # 4,125 training tumor MRI scans
│       │   └── no tumor/      # 4,152 training normal MRI scans
│       └── Testing/
│           ├── tumor/         # 898 testing tumor MRI scans
│           └── no tumor/      # 918 testing normal MRI scans
├── Brain Tumor/               # Sample positive MRI scans for quick testing
└── Normal/                    # Sample normal MRI scans for quick testing
```

---

## 📈 Model Performance & Evaluation

Evaluation results from the validation/test suite (documented in `Accuracy.txt`):

```text
============================================================
NeuroScan AI - Brain Tumor Detection Performance Summary
============================================================
Accuracy:    92.57%   (Overall correct classification rate)
Precision:   89.34%   (Positive prediction reliability)
Recall:      96.70%   (Sensitivity: catches >96% of all tumor cases)
F1-Score:    92.88%   (Harmonic mean of precision and recall)
============================================================
```

### Confusion Matrix Breakdown (1,816 Test Scans)
- **True Positives (Tumor detected correctly)**: 868 scans
- **True Negatives (Normal detected correctly)**: 814 scans
- **False Negatives (Tumor missed)**: ~30 scans (very low due to 96.7% recall)
- **False Positives (Normal flagged)**: ~104 scans

---

## 🏗️ Project Structure

```text
Project/
├── app.py                         # Flask application & inference backend
├── best_brain_tumor_model.keras   # Trained CNN model weights (~57 MB)
├── module.ipynb                   # End-to-end dataset pipeline, training, & Grad-CAM notebook
├── model2.ipynb                   # Experimental / prototype training notebook
├── Accuracy.txt                   # Recorded model evaluation metrics
├── requirements.txt               # Python package dependencies
├── test_app.py                    # Automated test suite
├── .gitignore                     # Git ignore rules (virtualenvs, cache, checkpoints)
├── templates/                     # Flask Jinja2 HTML templates
│   ├── base.html                  # Master HUD navigation & layout
│   ├── first.html                 # Hero landing page
│   ├── login.html                 # Login & authentication page
│   ├── index.html                 # Diagnostic analysis & upload workspace
│   ├── result.html                # Diagnostic report, confidence gauge & Grad-CAM viewer
│   ├── performance.html           # Performance metrics & confusion matrix
│   └── chart.html                 # Dataset distribution donut chart
├── static/                        # Static UI assets
│   ├── css/style.css              # Custom styling, animations & glowing effects
│   └── images/neuroscan-hero.jpg  # Background hero asset
├── tamplete/                      # React + TypeScript + Vite frontend
│   ├── src/                       # React components & application state
│   ├── package.json               # Frontend dependencies
│   └── vite.config.ts             # Vite build & development configuration
└── upload/                        # Dataset & sample test scans
    ├── Brain Tumor/               # Sample tumor test images (e.g. Te-gl_0010.jpg)
    ├── Normal/                    # Sample normal test images (e.g. MR0003 (4).jpg)
    └── Dataset/                   # Full dataset partitioned into Training/ & Testing/
```

---

## 🚀 Installation & Setup

### 1. Prerequisites
- **Python 3.9+** (Python 3.10 - 3.13 supported)
- **Git** (with Git LFS support if handling models > 100 MB)
- Virtual environment (recommended)

### 2. Clone the Repository
```bash
git clone https://github.com/11mustafa/Brain_tumor.git
cd Brain_tumor
```

### 3. Create & Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🖥️ Running the Application

### 1. Start the Flask Backend Server
```bash
python app.py
```
By default, the server starts at `http://127.0.0.1:5000/`.

### 2. Access the Web Interfaces

#### Flask Web Interface:
Navigate to:
```text
http://127.0.0.1:5000/
```
- Click **Access Workspace** (or log in via `/login` with credentials, e.g. `admin` / `password`).
- Drag and drop any Brain MRI image from `upload/Brain Tumor/` or `upload/Normal/`.
- Click **Execute Diagnostic Pipeline**.
- View the **AI Analysis Report** with the confidence ring, **Tumor Focus (Red)** overlay, thermal heatmap, and clinical symptom indicators.

#### React + Vite Frontend (Optional):
```bash
cd tamplete
npm install
npm run dev
```

---

## 🧪 Running Automated Tests

Run the test suite to verify form submissions, API predictions, Grad-CAM generation, and error handling:
```bash
python test_app.py
```

Expected output:
```text
=== Test 1: Upload Brain Tumor Image (Form) using upload\Brain Tumor\Te-gl_0010.jpg ===
Loading deep learning model from: C:\Project\best_brain_tumor_model.keras ...
Model loaded successfully!
Test 1 Passed: Tumor image correctly classified with Grad-CAM red localization in HTML!
=== Test 2: Upload Normal Image (Form) using upload\Normal\MR0003 (4).jpg ===
Test 2 Passed: Normal image correctly classified in HTML!
=== Test 3: API Predict Tumor (JSON) with Grad-CAM ===
Test 3 Passed! API JSON response: Result: Brain Tumor (82.28%)
  Grad-CAM localized tumor region: Upper Central Region (Peak: 1.0)
=== Test 4: API Predict Normal (JSON) ===
Test 4 Passed! API JSON response: Result: Normal (97.71%)
=== Test 5: Empty file upload ===
Test 5 Passed: Empty file handled gracefully!
ALL PREDICTION AND UPLOAD TESTS PASSED SUCCESSFULLY!
```

---

## 📓 Jupyter Notebooks

- **`module.ipynb`** *(Recommended)*:
  - Memory-safe streaming `tf.data.Dataset` pipeline for loading all 10,093 images.
  - Data augmentation and 4-block CNN architecture definition.
  - Model training with Adam optimizer and checkpoint saving.
  - Confusion matrix, classification report generation, and Grad-CAM visualization.
- **`model2.ipynb`**:
  - Experimental training notebook with data splitting and exploratory analysis.

To launch Jupyter:
```bash
jupyter notebook module.ipynb
```

---

## 🩺 Clinical Disclaimer

*NeuroScan AI is developed for educational, research, and diagnostic assistance purposes. It should be used as a supplementary clinical decision support tool and not as an independent substitute for evaluation by a licensed radiologist or healthcare professional.*
