# =============================================================
# TASK 2: Emotion Recognition from Speech — CodeAlpha ML Internship
# =============================================================
# Objective  : Recognise human emotions from speech audio
# Features   : MFCCs, Chroma, Mel-Spectrogram, ZCR, RMS
# Models     : CNN (deep learning) + MLP baseline
# Datasets   : RAVDESS / TESS / EMO-DB  (auto-demo with synthetic data)
# =============================================================
# Install requirements:
#   pip install librosa soundfile tensorflow scikit-learn matplotlib seaborn
# =============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Audio / feature extraction
import librosa
import librosa.display

# ML / DL
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.neural_network import MLPClassifier

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical


# ------------------------------------------------------------------
# EMOTION LABELS  (RAVDESS coding)
# ------------------------------------------------------------------
EMOTIONS = {
    "01": "neutral",  "02": "calm",    "03": "happy",
    "04": "sad",      "05": "angry",   "06": "fearful",
    "07": "disgust",  "08": "surprised"
}
EMOTION_LIST = list(EMOTIONS.values())


# ------------------------------------------------------------------
# 1. FEATURE EXTRACTION
# ------------------------------------------------------------------
def extract_features(file_path, sr=22050, duration=3):
    """
    Extract a rich feature vector from a WAV file.
    Returns a 1-D numpy array of shape (193,).
    """
    try:
        audio, sample_rate = librosa.load(file_path, sr=sr, duration=duration)
    except Exception as e:
        print(f"  ⚠ Could not load {file_path}: {e}")
        return None

    features = []

    # MFCCs (40 coefficients × mean + std = 80 features)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    features.extend(np.mean(mfccs, axis=1))
    features.extend(np.std(mfccs,  axis=1))

    # Chroma (12 × mean + std = 24 features)
    stft   = np.abs(librosa.stft(audio))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma,  axis=1))

    # Mel-spectrogram (128 → mean = 128 features)
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
    features.extend(np.mean(mel, axis=1))

    # Zero Crossing Rate (1)
    zcr = librosa.feature.zero_crossing_rate(audio)
    features.append(np.mean(zcr))

    # RMS Energy (1)
    rms = librosa.feature.rms(y=audio)
    features.append(np.mean(rms))

    # Spectral Centroid (1)
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)
    features.append(np.mean(spectral_centroid))

    return np.array(features, dtype=np.float32)  # shape ~ (316,)


# ------------------------------------------------------------------
# 2. DATASET LOADING  (RAVDESS folder structure)
# ------------------------------------------------------------------
def load_ravdess_dataset(data_path):
    """
    Expects RAVDESS directory structure:
        data_path/
          Actor_01/
            03-01-01-01-01-01-01.wav   ← emotion code is 3rd segment
          Actor_02/
          ...
    """
    X, y = [], []
    for root, _, files in os.walk(data_path):
        for fname in files:
            if not fname.endswith(".wav"):
                continue
            parts   = fname.split("-")
            emotion = EMOTIONS.get(parts[2], None)
            if emotion is None:
                continue
            feats = extract_features(os.path.join(root, fname))
            if feats is not None:
                X.append(feats)
                y.append(emotion)
    print(f"  Loaded {len(X)} samples from RAVDESS.")
    return np.array(X), np.array(y)


# ------------------------------------------------------------------
# 3. SYNTHETIC DATA (fallback demo when no real audio available)
# ------------------------------------------------------------------
def generate_synthetic_dataset(n_samples=1600, n_features=316, seed=42):
    """
    Creates fake feature vectors so the pipeline runs end-to-end
    without a real audio dataset.  Replace with load_ravdess_dataset()
    when you have the actual data.
    """
    np.random.seed(seed)
    emotions_balanced = EMOTION_LIST * (n_samples // len(EMOTION_LIST))
    y = np.array(emotions_balanced[:n_samples])

    # Give each emotion a slightly different mean to make learning possible
    X = []
    for emo in y:
        idx   = EMOTION_LIST.index(emo)
        mean  = idx * 0.3
        noise = np.random.randn(n_features) * 0.5
        X.append(mean + noise)
    print(f"  Generated {n_samples} synthetic samples ({len(EMOTION_LIST)} classes).")
    return np.array(X, dtype=np.float32), y


# ------------------------------------------------------------------
# 4. BUILD CNN MODEL
# ------------------------------------------------------------------
def build_cnn(input_shape, n_classes):
    model = Sequential([
        # Reshape to (timesteps, 1) for Conv1D
        tf.keras.layers.Reshape((input_shape, 1), input_shape=(input_shape,)),

        Conv1D(64, 5, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.3),

        Conv1D(128, 5, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.3),

        Conv1D(256, 5, activation="relu", padding="same"),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dropout(0.4),

        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ------------------------------------------------------------------
# 5. VISUALISATION
# ------------------------------------------------------------------
def plot_emotion_recognition(history, y_test, y_pred, label_encoder):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Emotion Recognition from Speech — Results", fontsize=15, fontweight="bold")

    # Training curves
    ax = axes[0]
    ax.plot(history.history["accuracy"],     label="Train Acc",  color="#2ecc71", lw=2)
    ax.plot(history.history["val_accuracy"], label="Val Acc",    color="#e74c3c", lw=2)
    ax.plot(history.history["loss"],         label="Train Loss", color="#3498db", lw=2, ls="--")
    ax.plot(history.history["val_loss"],     label="Val Loss",   color="#e67e22", lw=2, ls="--")
    ax.set_title("Training History")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Confusion matrix
    ax = axes[1]
    classes = label_encoder.classes_
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_title("Confusion Matrix — CNN")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0,  fontsize=7)

    # Per-class accuracy bar
    ax = axes[2]
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    colors = plt.cm.RdYlGn(per_class_acc)
    bars = ax.barh(classes, per_class_acc, color=colors)
    ax.set_xlim(0, 1)
    ax.set_title("Per-Class Accuracy")
    ax.set_xlabel("Accuracy")
    for bar, val in zip(bars, per_class_acc):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig("task2_emotion_recognition_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n  📊 Plot saved → task2_emotion_recognition_results.png")


def visualise_mfcc(file_path=None):
    """Show MFCC heatmap for one audio file (or a synthetic signal)."""
    if file_path and os.path.exists(file_path):
        audio, sr = librosa.load(file_path, duration=3)
    else:
        sr    = 22050
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 3, sr * 3))  # 440 Hz tone

    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfccs, x_axis="time", sr=sr, cmap="coolwarm")
    plt.colorbar(label="Amplitude")
    plt.title("MFCC Feature Map (sample audio)")
    plt.tight_layout()
    plt.savefig("task2_mfcc_example.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  📊 MFCC plot saved → task2_mfcc_example.png")


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*62)
    print("  CodeAlpha ML Internship — Task 2: Emotion Recognition from Speech")
    print("="*62)

    RAVDESS_PATH = "./RAVDESS"   # ← set this to your RAVDESS folder

    if os.path.exists(RAVDESS_PATH):
        print(f"\n  Loading RAVDESS from: {RAVDESS_PATH}")
        X, y = load_ravdess_dataset(RAVDESS_PATH)
    else:
        print("\n  ⚠  RAVDESS folder not found → using SYNTHETIC data for demo.")
        print("     Download RAVDESS from: https://zenodo.org/record/1188976")
        X, y = generate_synthetic_dataset(n_samples=1600, n_features=316)

    # ── Encode labels ──────────────────────────────────────────
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)
    print(f"\n  Classes ({n_classes}): {list(le.classes_)}")

    # ── Scale features ─────────────────────────────────────────
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2, stratify=y_enc, random_state=42
    )

    y_train_cat = to_categorical(y_train, num_classes=n_classes)
    y_test_cat  = to_categorical(y_test,  num_classes=n_classes)

    # ── Build & train CNN ──────────────────────────────────────
    print("\n  Building CNN model …")
    cnn = build_cnn(X_train.shape[1], n_classes)
    cnn.summary()

    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(patience=5, factor=0.5, verbose=1),
    ]

    print("\n  Training CNN …")
    history = cnn.fit(
        X_train, y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # ── Evaluate CNN ───────────────────────────────────────────
    print("\n  Evaluating CNN …")
    y_pred_proba = cnn.predict(X_test)
    y_pred       = np.argmax(y_pred_proba, axis=1)
    acc          = accuracy_score(y_test, y_pred)
    print(f"\n  CNN Test Accuracy : {acc:.2%}")
    print("\n" + classification_report(
        y_test, y_pred, target_names=le.classes_
    ))

    # ── MLP Baseline ───────────────────────────────────────────
    print("\n  Training MLP baseline …")
    mlp = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=200, random_state=42)
    mlp.fit(X_train, y_train)
    mlp_acc = accuracy_score(y_test, mlp.predict(X_test))
    print(f"  MLP Baseline Test Accuracy : {mlp_acc:.2%}")

    # ── Visualise ──────────────────────────────────────────────
    plot_emotion_recognition(history, y_test, y_pred, le)
    visualise_mfcc()

    # ── Save model ─────────────────────────────────────────────
    cnn.save("task2_emotion_cnn_model.keras")
    print("  💾 Model saved → task2_emotion_cnn_model.keras")

    print("\n  ✅ Task 2 complete!\n")
