# Plant Disease Detection CNN

A custom Convolutional Neural Network trained on the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) to detect diseases across 21 plant-disease categories covering Apple, Corn, Potato, and Tomato crops.

**Test Accuracy: 92.89%**

---

## Dataset

- **Source:** PlantVillage (Kaggle) — color images
- **Classes:** 21 (4 Apple, 4 Corn, 3 Potato, 10 Tomato)
- **Split:** 80% train / 10% validation / 10% test
- **Training samples:** 21,860 | Validation: 2,731 | Test: 2,744

### Classes
| Crop | Diseases |
|---|---|
| Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| Corn | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## Model Architecture

Custom CNN with 4 convolutional blocks + dense head:

```
Input (224×224×3)
→ Conv2D(32)  + BatchNorm + MaxPool
→ Conv2D(64)  + BatchNorm + MaxPool
→ Conv2D(128) + BatchNorm + MaxPool
→ Conv2D(256) + BatchNorm + MaxPool
→ GlobalAveragePooling2D
→ Dense(64, relu) + Dropout(0.5)
→ Dense(128, relu) + Dropout(0.5)
→ Dense(21, softmax)
```

- **Regularization:** L2 (λ=0.001) on all Conv and Dense layers
- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Callbacks:** EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

---

## Results

| Metric | Score |
|---|---|
| Validation Accuracy | 92.60% |
| Validation Loss | 0.4421 |
| Test Accuracy | **92.89%** |
| Test Loss | 0.4553 |

### Per-class highlights (Test set)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Corn Common Rust | 1.00 | 1.00 | 1.00 |
| Corn Healthy | 1.00 | 0.99 | 1.00 |
| Tomato Mosaic Virus | 0.97 | 1.00 | 0.99 |
| Tomato Yellow Leaf Curl Virus | 1.00 | 0.97 | 0.98 |
| Corn Cercospora Leaf Spot | 0.97 | 0.63 | 0.77 |

---

## Setup

### Run on Google Colab (recommended)

Upload `plant_disease_detection.ipynb` to [colab.research.google.com](https://colab.research.google.com). The notebook handles dataset download via Kaggle API — you'll need to upload your `kaggle.json` credentials when prompted.

### Run locally

```bash
pip install tensorflow keras scikit-learn opencv-python pillow matplotlib seaborn kaggle kagglehub
```

Download the dataset:
```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip
```

---

## Tech Stack

| Library | Purpose |
|---|---|
| `TensorFlow / Keras` | Model architecture, training, callbacks |
| `scikit-learn` | Train/val/test split, classification report, confusion matrix |
| `OpenCV / PIL` | Image loading and preprocessing |
| `matplotlib / seaborn` | Accuracy/loss curves, confusion matrix visualization |
| `kagglehub` | Dataset download |
