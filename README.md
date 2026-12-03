# 🫁 Pneumonia Detection from Chest X-Ray Images using CNN

A Convolutional Neural Network (CNN) built with TensorFlow/Keras that classifies chest X-ray images as **Normal** or **Pneumonia**.

> ⚠️ **Disclaimer:** This project is for educational purposes only. It is **not** a medical device and must not be used for real diagnosis or clinical decisions.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Limitations & Future Work](#limitations--future-work)
- [Author](#author)

---

## Overview

Pneumonia is a serious lung infection that is commonly diagnosed using chest X-rays. This project trains a CNN from scratch to automatically distinguish healthy chest X-rays from those showing pneumonia, and evaluates it using accuracy, precision, recall, a confusion matrix, and a classification report.

## Dataset

- **Name:** Chest X-Ray Images (Pneumonia)
- **Source:** [Kaggle – paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Classes:** `NORMAL`, `PNEUMONIA`
- **Splits:** `train`, `val`, `test`

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Train | 1,341 | 3,875 | 5,216 |
| Test | 234 | 390 | 624 |

After the 85/15 train/validation split: **4,434 training** and **782 validation** images.

**Notes on the data:**
- The dataset is **imbalanced** (about 3:1 PNEUMONIA to NORMAL). This is handled using balanced class weights (NORMAL: 1.94, PNEUMONIA: 0.67).
- The official `val` folder has only 16 images, which is too small to be reliable. Instead, **15% of the training set** is used for validation via `validation_split`.

The dataset is **not included** in this repository. See [Getting Started](#getting-started) for how to download it.

## Project Workflow

1. Set up the Kaggle API and download the dataset
2. Explore and visualize the data (sample images, class distribution)
3. Preprocess images (resize, normalize, augment)
4. Build the CNN model
5. Train with callbacks (early stopping, learning-rate reduction, checkpointing)
6. Plot training history
7. Evaluate on the test set (accuracy, precision, recall, confusion matrix, classification report)
8. Predict on single custom images
9. Save the trained model

### Preprocessing & Augmentation
| Setting | Value |
|---|---|
| Image size | 150 × 150 |
| Color mode | Grayscale (1 channel) |
| Batch size | 32 |
| Rescaling | 1/255 |
| Rotation | ±15° |
| Width / height shift | 10% |
| Shear | 0.1 |
| Zoom | 0.15 |
| Horizontal flip | Yes |
| Validation split | 15% of training data |

## Model Architecture

A sequential CNN with four convolutional blocks followed by a dense classifier:

```
Input (150×150×1)
 ├─ Conv2D(32)  → BatchNorm → MaxPool
 ├─ Conv2D(64)  → BatchNorm → MaxPool
 ├─ Conv2D(128) → BatchNorm → MaxPool
 ├─ Conv2D(128) → BatchNorm → MaxPool
 ├─ Flatten
 ├─ Dense(256, ReLU)
 ├─ Dropout(0.5)
 └─ Dense(1, Sigmoid)   → NORMAL vs PNEUMONIA
```

**Training configuration**
- Optimizer: Adam
- Loss: Binary cross-entropy
- Metrics: Accuracy, Precision, Recall
- Epochs: up to 20
- Callbacks: `EarlyStopping` (patience 5), `ReduceLROnPlateau` (factor 0.5, patience 3), `ModelCheckpoint` (saves best model)
- Class weights: computed with `balanced` strategy
- Total parameters: 2,896,385 (about 11 MB)
- Training time: about 42 seconds per epoch on a Colab T4 GPU
- Saved files: `best_pneumonia_model.h5` (best checkpoint) and `pneumonia_cnn_final.h5` (final model)

## Results

Evaluated on the official held-out **test set (624 images: 234 Normal, 390 Pneumonia)** using the best checkpoint (lowest validation loss, epoch 16).

| Metric | Score |
|---|---|
| Test Accuracy | **91.51%** |
| Test Precision | **92.88%** |
| Test Recall | **93.59%** |

**Classification report**

```
              precision    recall  f1-score   support

      NORMAL       0.89      0.88      0.89       234
   PNEUMONIA       0.93      0.94      0.93       390

    accuracy                           0.92       624
   macro avg       0.91      0.91      0.91       624
weighted avg       0.91      0.92      0.91       624
```

**Confusion matrix**

|  | Predicted NORMAL | Predicted PNEUMONIA |
|---|---|---|
| **Actual NORMAL** | 206 | 28 |
| **Actual PNEUMONIA** | 25 | 365 |

![Confusion Matrix](images/confusion_matrix.png)

**Training history**

![Training History](images/training_history.png)

**Class distribution**

![Class Distribution](images/class_distribution.png)

> **Note:** Validation accuracy fluctuated a lot between epochs (see the training curves), even though training accuracy rose steadily to about 96.5%. The best validation epoch (val loss 0.101, val accuracy 95.5%) was restored for the final model.

## Getting Started

### Option 1: Run in Google Colab (easiest)
1. Open `Pneumonia_Detection_CNN.ipynb` in [Google Colab](https://colab.research.google.com/) (File → Upload notebook, or open it from GitHub).
2. Set the runtime to GPU: *Runtime → Change runtime type → GPU*.
3. Get your Kaggle API token:
   - Go to [kaggle.com/settings](https://www.kaggle.com/settings)
   - Under **API**, click **Create New Token** to download `kaggle.json`
4. Run all cells and upload `kaggle.json` when prompted.

### Option 2: Run locally
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/pneumonia-detection-cnn.git
cd pneumonia-detection-cnn

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset (requires kaggle.json in ~/.kaggle/)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d chest_xray_data

# 5. Launch the notebook
jupyter notebook Pneumonia_Detection_CNN.ipynb
```

> The notebook uses Colab-specific paths (`/content/...`) and `google.colab.files`. If running locally, update `BASE_DIR` and skip the Colab upload cell.

### Predicting on a single image
After training (or loading the saved model), you can classify a custom X-ray in the notebook's single-image prediction section. A sigmoid output above 0.5 means **PNEUMONIA**, otherwise **NORMAL**.

## Project Structure

```
pneumonia-detection-cnn/
├── Pneumonia_Detection_CNN.ipynb   # Main notebook
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Files excluded from git
└── images/                         # Plots used in the README
```

## Tech Stack

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib & Seaborn
- scikit-learn
- Kaggle API
- Google Colab

## Limitations & Future Work

- Trained on a single public dataset, so it may not generalize to X-rays from other hospitals or devices.
- Validation performance was unstable from epoch to epoch. Using a fixed, non-augmented validation set and a lower learning rate could make training more stable.
- About 7% of test images were misclassified (28 false positives, 25 false negatives). In a medical setting, false negatives are the more serious error.
- The model is not clinically validated.
- Possible improvements:
  - Transfer learning (VGG16, ResNet50, EfficientNet, DenseNet)
  - Grad-CAM visualizations to show which regions drive predictions
  - Hyperparameter tuning and cross-validation
  - A Streamlit/Gradio web app for uploading X-rays and getting predictions
  - Multi-class classification (bacterial vs. viral pneumonia)

## Author

**Your Name**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)

## Acknowledgements

- Dataset by [Paul Mooney](https://www.kaggle.com/paultimothymooney) on Kaggle
- Original data: Kermany et al., *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data

## License

This project is licensed under the MIT License. Add a `LICENSE` file if you choose this.
