# ✏️ Handwritten Equation Solver – Deep Learning Web & GUI App

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11+-orange.svg)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-success.svg)](https://fastapi.tiangolo.com/)

A full-stack machine learning pipeline that parses, classifies, and evaluates handwritten mathematical equations in real-time. This project features a **custom 15-class Convolutional Neural Network (CNN)** for symbol recognition, an OpenCV-based segmentation pipeline, and a stunning **FastAPI + Vanilla JS browser UI**.

It also includes an alternate baseline model (LSTM-based RNN) and a desktop Tkinter GUI.

### 🌟 Key Features

*   **High Accuracy CNN**: Custom Convolutional Neural Network architecture achieving **95.1% test accuracy** and a **99.2% F1-score** on decimal points.
*   **Robust Image Segmentation**: OpenCV pipeline using Otsu Binarisation, contour detection, and overlapping bounding-box resolution.
*   **Modern Web App**: `server.py` hosts a beautifully styled glassmorphic web UI using HTML5 Canvas, Vanilla JS, and FastAPI.
*   **Desktop App**: Offline interactive Tkinter UI (`app.py`) featuring dark mode, adjustable brush physics, and undo tracking.
*   **Safe Evaluation**: Uses a regex-validated evaluator (`safe_eval`) to prevent arbitrary code execution vulnerabilities during inference.

---

## 🛠️ Supported Symbols (15 Classes)

| Category | Symbols |
| :--- | :--- |
| **Digits** | `0` through `9` |
| **Operators** | `+`, `-`, `×`, `÷` |
| **Punctuation**| `.` (Decimal Point) |

---

## 🚀 Installation & Setup

### 1. Requirements

Ensure you have **Python 3.11** installed. Clone the repository and install the required dependencies:

```bash
git clone https://github.com/YOUR_USERNAME/handwritten-equation-solver.git
cd handwritten-equation-solver

pip install tensorflow opencv-python pillow scikit-learn matplotlib fastapi uvicorn
```

### 2. Dataset Preparation (Optional for Inference)

The trained model weights are located in `saved_models/`. If you want to train from scratch, download the [Kaggle handwritten math symbols dataset](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols) and structure it as follows:

```
dataset/
├── 0/ ... 9/
├── add/
├── sub/
├── mul/
├── div/
└── dec/
```

---

## 💻 Usage

### 🌐 1. Launch the Web App (Recommended)

Run the FastAPI backend server:

```bash
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```
Then navigate to **http://localhost:8000** in your web browser. Draw your equation (e.g., `3.14 + 2`) on the interactive canvas and hit "Solve"!

### 🖥️ 2. Launch the Desktop GUI

Run the native Tkinter app:

```bash
python app.py --model saved_models/CNN_best.keras
```

### 🧠 3. Train the Models

Train the CNN (and optionally the LSTM baseline) from scratch:

```bash
# Train CNN only on the dataset path
python train.py --dataset_dir ./dataset --skip_rnn

# Evaluate performance metrics & confusion matrix
# Outputs will be saved to plots/
```

---

## 🏗️ Architecture

```mermaid
graph TD;
    Canvas[Canvas Image Input] --> Segment[Grayscale & Otsu Threshold];
    Segment --> Contours[Contour Detection & Box Merging L→R];
    Contours --> Preprocess[Pad, Resize 32x32, Normalise];
    Preprocess --> CNN[CNN Inference 15 Classes];
    CNN --> StringReg[String Reconstruction];
    StringReg --> Eval[Regex-based Safe Eval];
    Eval --> Result[Floating Point Result];
```

### Convolutional Neural Network Details
- **Architecture**: 3-block 2D Convolution layers (32 → 64 → 128 filters).
- **Techniques**: Batch Normalisation, Initial MaxPooling, Dropout(0.5) for regularisation, and L2 constraints.
- **Parameters**: 621,262 total params.
- **Data Augmentation**: `ImageDataGenerator` applying ±15° rotation, 10% translation, 10% zoom, and shearing.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to fork the repository and submit PRs for any improvements.

📝 **License**: MIT
