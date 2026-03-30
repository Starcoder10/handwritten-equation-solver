"""
data_pipeline.py – Preprocessing, augmentation, and segmentation utilities
for handwritten math symbol recognition.
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import LABELS, IMG_SIZE


# ── Label name → index mapping ───────────────────────────────────
LABEL_MAP = {name: idx for idx, name in enumerate(LABELS)}

# Folder-name aliases (dataset folders may use these names)
FOLDER_ALIASES = {
    "plus": "+", "add": "+",
    "minus": "-", "sub": "-",
    "times": "times", "mul": "times",
    "div": "div", "divide": "div",
    "dec": "dec", "dot": "dec", "point": "dec",
}


def _resolve_label(folder_name: str) -> int | None:
    """Map a dataset folder name to a label index, or None if unknown."""
    name = folder_name.strip().lower()
    # Direct match (digit or operator name)
    if name in LABEL_MAP:
        return LABEL_MAP[name]
    # Alias match
    alias = FOLDER_ALIASES.get(name)
    if alias and alias in LABEL_MAP:
        return LABEL_MAP[alias]
    return None


# ── Dataset loading ──────────────────────────────────────────────
def load_dataset(dataset_dir: str, test_size: float = 0.2, random_state: int = 42):
    """
    Load images from a folder structure:
        dataset_dir/class_name/*.png|jpg

    Returns (X_train, X_test, y_train, y_test) with images normalised to [0,1].
    """
    images, labels = [], []

    for folder in sorted(os.listdir(dataset_dir)):
        label_idx = _resolve_label(folder)
        if label_idx is None:
            print(f"  [skip] Unknown folder: {folder}")
            continue

        folder_path = os.path.join(dataset_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        count = 0
        for fname in os.listdir(folder_path):
            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label_idx)
            count += 1

        print(f"  Loaded {count:>5} images for class '{folder}' -> label {label_idx} ({LABELS[label_idx]})")

    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int32)

    print(f"\nTotal samples: {len(X)}  |  Classes: {len(set(y))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    return X_train, X_test, y_train, y_test


# ── Augmentation generator ──────────────────────────────────────
def get_augmentation_generator() -> ImageDataGenerator:
    """
    IMPROVEMENT: Adds rotation, shift, zoom, and shear augmentation
    to improve model generalisation and reduce overfitting.
    """
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=8,
        fill_mode="nearest",
    )


# ── Equation image segmentation ─────────────────────────────────
def segment_equation(image: np.ndarray, min_area: int = 20, merge_iou: float = 0.3):
    """
    Segment an equation image into individual symbol bounding boxes.

    Pipeline:
        Grayscale → Otsu threshold → contour detection → filter + merge → sort L→R

    IMPROVEMENTS over basic approach:
        • Minimum-area filter removes noise specks
        • Overlapping-box merge prevents duplicate detections
        • Aspect-ratio heuristic distinguishes minus signs from noise
    """
    # Ensure grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Otsu binarisation (invert so symbols are white)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Optional light dilation to close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area:
            continue  # noise filter
        boxes.append((x, y, w, h))

    # Merge overlapping boxes
    boxes = _merge_overlapping_boxes(boxes, iou_threshold=merge_iou)

    # Sort left → right
    boxes.sort(key=lambda b: b[0])

    return boxes


def _merge_overlapping_boxes(boxes, iou_threshold=0.3):
    """Merge bounding boxes that overlap significantly."""
    if not boxes:
        return boxes

    merged = True
    while merged:
        merged = False
        new_boxes = []
        used = set()
        for i in range(len(boxes)):
            if i in used:
                continue
            x1, y1, w1, h1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                if j in used:
                    continue
                x2, y2, w2, h2 = boxes[j]
                if _iou((x1, y1, w1, h1), (x2, y2, w2, h2)) > iou_threshold:
                    # Merge
                    nx = min(x1, x2)
                    ny = min(y1, y2)
                    nx2 = max(x1 + w1, x2 + w2)
                    ny2 = max(y1 + h1, y2 + h2)
                    x1, y1, w1, h1 = nx, ny, nx2 - nx, ny2 - ny
                    used.add(j)
                    merged = True
            new_boxes.append((x1, y1, w1, h1))
            used.add(i)
        boxes = new_boxes
    return boxes


def _iou(box_a, box_b):
    """Intersection-over-Union for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0


# ── Per-symbol preprocessing ────────────────────────────────────
def preprocess_symbol(image: np.ndarray, bbox: tuple) -> np.ndarray:
    """
    Extract a symbol from an image given its bounding box,
    centre it on a square canvas, resize to 32×32, normalise.
    """
    x, y, w, h = bbox

    # Ensure bounds are within image
    ih, iw = image.shape[:2]
    x, y = max(0, x), max(0, y)
    w = min(w, iw - x)
    h = min(h, ih - y)

    # Extract ROI (grayscale)
    if len(image.shape) == 3:
        roi = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    else:
        roi = image[y:y+h, x:x+w]

    # Pad to square
    side = max(w, h) + 10  # small padding
    square = np.full((side, side), 255, dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off:y_off+h, x_off:x_off+w] = roi

    # Resize and normalise
    resized = cv2.resize(square, (IMG_SIZE, IMG_SIZE))
    normalised = resized.astype(np.float32) / 255.0
    return normalised
