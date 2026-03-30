"""
train.py – Full training loop with evaluation, confusion matrix, and plots.
Trains both CNN and improved LSTM-based RNN on handwritten math symbols.
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt

import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from model import build_cnn, build_rnn, LABELS, IMG_SIZE
from data_pipeline import load_dataset, get_augmentation_generator


def parse_args():
    p = argparse.ArgumentParser(description="Train CNN / LSTM on handwritten math symbols")
    p.add_argument("--dataset_dir", type=str, default="./dataset",
                   help="Path to dataset root (subfolders per class)")
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size")
    p.add_argument("--skip_rnn", action="store_true", help="Skip RNN training")
    return p.parse_args()


def plot_history(history, model_name: str, save_dir: str = "plots"):
    """Save accuracy & loss curves."""
    os.makedirs(save_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title(f"{model_name} – Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title(f"{model_name} – Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved training curves -> {path}")

def plot_confusion(y_true, y_pred, model_name: str, save_dir: str = "plots"):
    """Save confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{model_name} – Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix -> {path}")


def train_model(model, model_name, X_train, y_train, X_test, y_test,
                epochs, batch_size, use_augmentation=True):
    """Train a single model with callbacks and evaluation."""
    save_dir = "saved_models"
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, f"{model_name}_best.keras")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            best_path, monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1,
        ),
    ]

    print(f"\n{'='*60}")
    print(f"  Training {model_name}  ({epochs} epochs, batch {batch_size})")
    print(f"{'='*60}\n")

    if use_augmentation:
        datagen = get_augmentation_generator()
        # Augmentation expects 4-D input
        X_aug = X_train[..., np.newaxis] if X_train.ndim == 3 else X_train
        datagen.fit(X_aug)
        history = model.fit(
            datagen.flow(X_aug, y_train, batch_size=batch_size),
            validation_data=(X_test[..., np.newaxis] if X_test.ndim == 3 else X_test, y_test),
            epochs=epochs,
            callbacks=callbacks,
            steps_per_epoch=len(X_train) // batch_size,
        )
    else:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
        )

    # Evaluation
    print(f"\n  Evaluating {model_name} on test set …")
    if model_name == "CNN":
        X_eval = X_test[..., np.newaxis] if X_test.ndim == 3 else X_test
    else:
        X_eval = X_test
    y_pred = np.argmax(model.predict(X_eval), axis=1)
    print(classification_report(y_test, y_pred, target_names=LABELS, digits=4))

    # Plots
    plot_history(history, model_name)
    plot_confusion(y_test, y_pred, model_name)

    return history


def main():
    args = parse_args()

    # ── Load data ────────────────────────────────────────────────
    print("Loading dataset …")
    X_train, X_test, y_train, y_test = load_dataset(args.dataset_dir)
    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ── Train CNN ────────────────────────────────────────────────
    X_train_cnn = X_train[..., np.newaxis]   # (N, 32, 32, 1)
    X_test_cnn = X_test[..., np.newaxis]

    cnn = build_cnn()
    train_model(cnn, "CNN", X_train, y_train, X_test, y_test,
                args.epochs, args.batch_size, use_augmentation=True)

    # ── Train LSTM/RNN ───────────────────────────────────────────
    if not args.skip_rnn:
        rnn = build_rnn()   # input: (N, 32, 32) – sequence of rows
        train_model(rnn, "LSTM", X_train, y_train, X_test, y_test,
                    args.epochs, args.batch_size, use_augmentation=False)

    print("\n✅ Training complete! Models saved in saved_models/")


if __name__ == "__main__":
    main()
