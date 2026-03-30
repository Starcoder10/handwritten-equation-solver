"""
model.py – CNN & improved RNN (LSTM) architecture definitions
for handwritten math symbol classification (14 classes).
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# ── Label mapping ────────────────────────────────────────────────
LABELS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "times", "div", "dec"
]
NUM_CLASSES = len(LABELS)
IMG_SIZE = 32


# ── CNN (Primary model – targeting ≥94% accuracy) ───────────────
def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    """
    3× Conv→BatchNorm→MaxPool blocks (32→64→128 filters),
    Flatten, Dropout(0.5), Dense(256, L2), Dense(num_classes, softmax).
    """
    model = models.Sequential(name="CNN_Classifier")

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                            input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # Classifier head
    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(256, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Improved RNN (LSTM-based – replaces SimpleRNN baseline) ─────
def build_rnn(input_shape=(IMG_SIZE, IMG_SIZE), num_classes=NUM_CLASSES):
    """
    Treat the 32×32 image as a sequence of 32 rows, each with 32 features.
    3× LSTM layers (128→64→32) with Dropout(0.3) → Dense → Softmax.

    IMPROVEMENT: LSTM replaces SimpleRNN for better gradient flow and
    long-range dependency capture, boosting accuracy well above ~60%.
    """
    model = models.Sequential(name="LSTM_Classifier")

    # LSTM stack
    model.add(layers.Input(shape=input_shape))
    model.add(layers.LSTM(128, return_sequences=True))
    model.add(layers.Dropout(0.3))

    model.add(layers.LSTM(64, return_sequences=True))
    model.add(layers.Dropout(0.3))

    model.add(layers.LSTM(32, return_sequences=False))
    model.add(layers.Dropout(0.3))

    # Classifier head
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Quick sanity check ───────────────────────────────────────────
if __name__ == "__main__":
    cnn = build_cnn()
    cnn.summary()
    print("\n" + "=" * 60 + "\n")
    rnn = build_rnn()
    rnn.summary()
