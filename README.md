# Colon_Cancer_Prediction

> An end-to-end computer vision pipeline for colon cancer classification using transfer learning, fine-tuning, explainable AI, ensemble learning, and statistical validation.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-green)]()
[![Medical AI](https://img.shields.io/badge/Domain-Medical%20AI-purple)]()

---

## Overview

This project evaluates multiple pretrained deep learning architectures for binary classification of colon CT images into:

* `Non_Cancer`
* `cancer`

The pipeline was designed with an emphasis on **reproducibility, model comparison, interpretability, and statistical validation** rather than relying on a single accuracy score.

Five architectures are evaluated:

* ResNet-50
* VGG-16
* VGG-19
* EfficientNet-B0
* Vision Transformer (ViT-B/16)

The best-performing models are subsequently combined using **soft-voting ensemble learning**.

---

## System Architecture

```text
                    Colon CT Images
                           │
                           ▼
                ┌─────────────────────┐
                │ Dataset Validation  │
                │ & Leakage Checks     │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Preprocessing &     │
                │ Data Augmentation   │
                └──────────┬──────────┘
                           │
             ┌─────────────┼─────────────┐
             │             │             │
             ▼             ▼             ▼
        ResNet-50       VGG-16        VGG-19
             │             │             │
             ├─────────────┼─────────────┤
             │             │
             ▼             ▼
       EfficientNet-B0   ViT-B/16
             │             │
             └──────┬──────┘
                    ▼
          Fine-Tuning & Evaluation
                    │
          ┌─────────┴─────────┐
          │                   │
          ▼                   ▼
      Grad-CAM++       Soft-Voting Ensemble
          │                   │
          └─────────┬─────────┘
                    ▼
           Statistical Analysis
                    │
                    ▼
              Final Results
```

---

## Dataset

The dataset is organized using the PyTorch `ImageFolder` convention.

```text
Split_Data/
├── train/
│   ├── Non_Cancer/
│   └── cancer/
├── val/
│   ├── Non_Cancer/
│   └── cancer/
└── test/
    ├── Non_Cancer/
    └── cancer/
```

### Dataset Distribution

| Split      | Non-Cancer | Cancer | Total |
| ---------- | ---------: | -----: | ----: |
| Train      |      4,761 |  3,176 | 7,937 |
| Validation |      1,020 |    681 | 1,701 |
| Test       |      1,021 |    681 | 1,702 |

**Total images: 11,340**

The test set contains **1,702 images** and is kept separate from training.

> The dataset is not included in this repository.

---

## Data Integrity

Before training, the pipeline performs dataset integrity checks.

### Patient-Level Overlap

Patient identifiers are extracted from filenames and compared between training and testing subsets.

### Duplicate Detection

MD5 hashes are used to identify identical images across the training and testing sets.

The notebook's recorded integrity check identified:

```text
Patient ID overlap: 1
Duplicate images (train ∩ test): 110
```

These findings should be investigated before treating the reported test performance as an unbiased estimate of generalization.

---

## Preprocessing

All images are resized to:

```text
224 × 224
```

### Training Augmentation

```text
Random Horizontal Flip
Random Rotation ±10°
Color Jitter
ImageNet Normalization
```

### Validation / Test

```text
Resize → Tensor → ImageNet Normalization
```

Batch size:

```text
32
```

Random seed:

```text
42
```

Deterministic CUDA settings are enabled to improve reproducibility.

---

# Models

## 1. ResNet-50

A residual convolutional architecture using ImageNet pretrained weights.

```text
Pretrained ResNet-50
        ↓
Frozen Backbone
        ↓
2-Class Fully Connected Layer
        ↓
Fine-Tuning
```

## 2. VGG-16

A deep convolutional network with the pretrained feature extractor initially frozen.

The final classifier is replaced with a binary classification head.

## 3. VGG-19

Similar transfer-learning strategy to VGG-16 with a deeper convolutional backbone.

## 4. EfficientNet-B0

A parameter-efficient CNN architecture using compound scaling and ImageNet pretrained weights.

## 5. ViT-B/16

A Vision Transformer model pretrained on ImageNet.

The transformer classification head is replaced with a two-class output layer.

---

# Training Strategy

The training pipeline consists of three stages.

### Stage 1 — Baseline

Each architecture is trained with its pretrained feature extractor frozen.

```text
Epochs: 5
Optimizer: Adam
Learning Rate: 1e-4
Loss: CrossEntropyLoss
```

### Stage 2 — Hyperparameter Search

Random search is performed for VGG-16 and VGG-19.

Search space:

```text
Learning Rate:
    1e-3
    1e-4
    1e-5

Optimizer:
    Adam
    AdamW

Epochs:
    5
    10
```

Six trials are executed for each architecture.

Recall is used as the primary selection criterion.

### Stage 3 — Fine-Tuning

The pretrained backbone is progressively unfrozen and fine-tuned.

The training pipeline uses:

* Validation loss monitoring
* Best-checkpoint saving
* Early stopping
* Training/validation curves

---

# Results

## Final Test Performance

| Model           |   Accuracy |     Recall |         F1 |    ROC-AUC |
| --------------- | ---------: | ---------: | ---------: | ---------: |
| **ResNet-50**   | **99.59%** | **99.56%** | **99.49%** | **99.98%** |
| VGG-16          |     99.53% |     99.27% |     99.41% |     99.97% |
| VGG-19          |     99.47% | **99.41%** |     99.34% |     99.97% |
| EfficientNet-B0 |     95.71% |     97.06% |     94.77% |     99.44% |
| ViT-B/16        |     98.71% |     97.65% |     98.37% |     99.93% |

### Key observation

**ResNet-50** achieved the highest individual accuracy, while **VGG-19** achieved the highest individual cancer recall among the five models.

---

# Ensemble Learning

Instead of selecting a single model, the project evaluates all model combinations using **soft voting**.

For each image:

```text
P(ensemble) =
    mean(P(model_1),
         P(model_2),
         ...,
         P(model_n))
```

The ensemble with the strongest recall/F1 combination was:

```text
ResNet-50 + VGG-19
```

### Ensemble Performance

| Metric   |      Score |
| -------- | ---------: |
| Accuracy |     99.82% |
| Recall   | **99.85%** |
| F1-Score | **99.78%** |
| ROC-AUC  | **99.99%** |

The ensemble improves cancer recall compared with the strongest individual models.

---

# Explainability

## Grad-CAM++

Grad-CAM++ is implemented to visualize the image regions contributing to model predictions.

Target layers are selected for:

```text
ResNet-50
VGG-16
VGG-19
EfficientNet-B0
ViT
```

For each architecture, the pipeline generates:

```text
Original Image
      +
Grad-CAM++ Heatmap
      ↓
Prediction Explanation
```

This makes the project more interpretable than a pure black-box classification pipeline.

---

# Evaluation

The evaluation pipeline reports:

* Accuracy
* Precision
* Recall / Sensitivity
* F1-score
* Specificity
* False Negative Rate
* ROC-AUC
* Confusion Matrix
* Classification Report

For medical classification, **recall/sensitivity** is particularly important because false negatives correspond to cancer cases incorrectly classified as non-cancer.

---

# Statistical Validation

Model improvements are evaluated using three statistical approaches.

## McNemar's Test

Used to compare prediction errors between the ensemble and individual models.

| Comparison                  | p-value | Significant |
| --------------------------- | ------: | :---------: |
| Ensemble vs ResNet-50       |  0.2207 |      No     |
| Ensemble vs VGG-16          |  0.1306 |      No     |
| Ensemble vs VGG-19          |  0.0412 |     Yes     |
| Ensemble vs EfficientNet-B0 | <0.0001 |     Yes     |
| Ensemble vs ViT             |  0.0002 |     Yes     |

Significance threshold:

```text
α = 0.05
```

## Bootstrap Confidence Intervals

1,000 bootstrap resamples are used to estimate 95% confidence intervals.

### Ensemble

| Metric  |   Mean |          95% CI |
| ------- | -----: | --------------: |
| Recall  | 0.9985 | 0.9954 – 1.0000 |
| F1      | 0.9979 | 0.9952 – 1.0000 |
| ROC-AUC | 0.9999 | 0.9999 – 1.0000 |

## Wilcoxon Signed-Rank Test

The ensemble probability distribution is compared against each individual model.

The recorded analysis reports statistically significant differences for all five comparisons.

---

# Repository Structure

```text
colon-cancer-classification/
│
├── README.md
├── Colon_Cancer_Final_Fixed.ipynb
│
├── results/
│   ├── training_curves_all_models.png
│   │
│   ├── confusion_resnet50.png
│   ├── confusion_vgg16.png
│   ├── confusion_vgg19.png
│   ├── confusion_efficientnet_b0.png
│   └── confusion_vit.png
│   │
│   ├── misclassified_resnet50.png
│   ├── misclassified_vgg16.png
│   ├── misclassified_vgg19.png
│   ├── misclassified_efficientnet_b0.png
│   └── misclassified_vit.png
│   │
│   ├── gradcam/
│   │   ├── gradcam_resnet50.png
│   │   ├── gradcam_vgg16.png
│   │   ├── gradcam_vgg19.png
│   │   ├── gradcam_efficientnet_b0.png
│   │   ├── gradcam_vit.png
│   │   └── gradcam_all_models_comparison.png
│   │
│   ├── ensemble/
│   │   └── ensemble_evaluation.png
│   │
│   └── significance/
│       ├── significance_analysis.png
│       └── significance_report.json
│
└── .gitignore
```

Model checkpoints and the original medical dataset should generally **not** be committed directly to GitHub.

---

# Installation

```bash
git clone https://github.com/<your-username>/colon-cancer-classification.git

cd colon-cancer-classification

pip install torch torchvision
pip install timm
pip install scikit-learn
pip install scipy
pip install statsmodels
pip install pandas numpy matplotlib seaborn pillow
```

---

# Usage

### 1. Prepare the dataset

Organize the dataset as:

```text
Split_Data/
├── train/
├── val/
└── test/
```

### 2. Update the dataset path

Inside the notebook:

```python
data_dir = "/path/to/Split_Data"
```

### 3. Run the notebook

```text
Colon_Cancer_Final_Fixed.ipynb
```

The complete pipeline can then be executed sequentially:

```text
Data Loading
     ↓
Integrity Checks
     ↓
Preprocessing
     ↓
Baseline Training
     ↓
Hyperparameter Search
     ↓
Fine-Tuning
     ↓
Evaluation
     ↓
Grad-CAM++
     ↓
Ensemble Learning
     ↓
Statistical Testing
```

---

# Reproducibility

The project uses a fixed seed:

```python
SEED = 42
```

Random states are initialized for:

* Python
* NumPy
* PyTorch
* CUDA

Additionally:

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

This helps reduce run-to-run variation.

---

# Engineering Decisions

### Why multiple architectures?

Different architectures learn different visual representations. Comparing CNN and transformer-based models provides a stronger benchmark than evaluating a single architecture.

### Why fine-tuning?

ImageNet pretrained features provide a useful initialization, while fine-tuning allows the networks to adapt to medical image characteristics.

### Why an ensemble?

Individual models make different errors. Probability-level aggregation can reduce model-specific errors and improve robustness.

### Why Grad-CAM++?

High classification performance alone does not explain why a model made a prediction. Grad-CAM++ provides a visual interpretation of model attention.

### Why statistical testing?

A small numerical improvement does not necessarily imply a meaningful improvement. Statistical tests provide additional evidence when comparing model predictions.

---

# Limitations

There is an important dataset-integrity consideration.

The notebook's recorded integrity check reports:

```text
Patient ID overlap: 1
Duplicate images across train/test: 110
```

Therefore, the reported test metrics should **not be interpreted as definitive evidence of clinical generalization** without resolving these overlaps and validating the pipeline on an independent, patient-disjoint external dataset.

Additional limitations include:

* Dataset size and diversity
* Potential dataset-specific bias
* Lack of external validation
* No prospective clinical validation
* High reported performance requiring careful leakage analysis

---

# Future Work

* Patient-level dataset splitting
* External validation
* Cross-dataset evaluation
* Larger multi-center datasets
* Model calibration
* Uncertainty estimation
* Weighted ensemble learning
* Additional explainability methods
* Clinical validation
* Deployment as a decision-support prototype

---

# Tech Stack

```text
Python
PyTorch
Torchvision
TIMM
Scikit-learn
SciPy
Statsmodels
NumPy
Pandas
Matplotlib
Seaborn
PIL
Google Colab
CUDA
```
