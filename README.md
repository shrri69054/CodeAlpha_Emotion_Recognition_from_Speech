# Task 2: Emotion Recognition from Speech

**CodeAlpha ML Internship**

## Objective
Recognize human emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) from speech audio using deep learning.

## Dataset
Designed for the **RAVDESS** dataset (Ryerson Audio-Visual Database of Emotional Speech and Song).

- **Download:** https://zenodo.org/record/1188976
- Place extracted actor folders under `./RAVDESS/`
- If the folder is absent, the script auto-generates **1,600 synthetic feature vectors** as a demo fallback.

### RAVDESS File Naming Convention
```
03-01-05-01-02-01-12.wav
   ^^  ← 3rd segment = emotion code (01=neutral … 08=surprised)
```

### Emotion Classes (8)
`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`

## Feature Extraction (316 features per sample)

| Feature Group | Count | Description |
|---|---|---|
| MFCC mean | 40 | Mel-Frequency Cepstral Coefficients (mean over time) |
| MFCC std | 40 | Standard deviation of MFCCs |
| Chroma mean | 12 | Pitch class energy (mean) |
| Chroma std | 12 | Pitch class energy (std) |
| Mel-spectrogram mean | 128 | Perceptual frequency representation |
| ZCR | 1 | Zero Crossing Rate |
| RMS | 1 | Root Mean Square energy |
| Spectral Centroid | 1 | Brightness of sound |

## Models Used

| Model | Type | Purpose |
|---|---|---|
| CNN (1D) | Deep Learning | Primary classifier |
| MLP | Sklearn baseline | Comparison baseline |

### CNN Architecture
- 3 × Conv1D blocks (64 → 128 → 256 filters) with BatchNorm + Dropout
- GlobalAveragePooling → Dense(128) → Softmax(8)
- Optimizer: Adam | Loss: categorical_crossentropy
- Callbacks: EarlyStopping (patience=10), ReduceLROnPlateau (patience=5)

## How to Run

### 1. Install dependencies
```bash
pip install librosa soundfile tensorflow scikit-learn matplotlib seaborn
```

### 2. (Optional) Download RAVDESS
```bash
# Download from https://zenodo.org/record/1188976
# Extract to ./RAVDESS/
```

### 3. Run the script
```bash
python task2_emotion_recognition.py
```

## Outputs
| File | Description |
|---|---|
| `task2_emotion_recognition_results.png` | Training curves, confusion matrix, per-class accuracy |
| `task2_mfcc_example.png` | MFCC heatmap visualization |
| `task2_emotion_cnn_model.keras` | Saved trained CNN model |
| `task2_emotion_recognition.csv` | Feature dataset (CSV) |

## Project Structure
```
task2_emotion_recognition.py
task2_emotion_recognition.csv
task2_emotion_recognition_results.png
task2_mfcc_example.png
task2_emotion_cnn_model.keras
README_task2_emotion_recognition.md
RAVDESS/          ← (optional) real audio dataset
```

## Expected Results (RAVDESS)
- **CNN Accuracy:** 65–80% (8-class problem)
- **MLP Baseline:** 50–65%

## Requirements
```
numpy
pandas
librosa
soundfile
tensorflow>=2.10
scikit-learn
matplotlib
seaborn
```
