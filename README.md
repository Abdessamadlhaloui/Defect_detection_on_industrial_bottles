# 🏭 Industrial Bottle Defect Detection

<div align="center">
  <img src="results/fig_5_4_predictions_exemples.png" alt="Prediction Examples" width="100%">
</div>

**Mini-project for AI in Industrial Environments** — Detecting manufacturing defects on bottles using the MVTec AD dataset. This project implements and compares two distinct approaches: Classical Computer Vision and Deep Learning.

---

## 📌 Overview

Binary classification of bottle images (**good** vs **defect**) using two approaches:

| Method | Approach | Key Techniques |
|--------|----------|----------------|
| **Classical** | Computer Vision | Reference comparison, SSIM, Histogram EQ, Otsu thresholding |
| **Deep Learning** | CNN | ResNet18 transfer learning, fine-tuning, data augmentation |

Both methods are fully integrated into **Gradio Web Interfaces**, featuring a premium "Glassmorphism" UI design, complete with custom CSS, interactive animations, and a cohesive LinkedIn Blue (`#0077b5`) color scheme.

---

## 🏗️ Project Architecture

The project has been carefully restructured for modularity and deployment readiness:

```text
mini_project/
│
├── app/                      # Premium Local UI Demonstrations
│   ├── app_classical.py      # Gradio app for the classical vision method
│   └── app_cnn.py            # Gradio app for the Deep Learning method
│
├── data/                     # MVTec AD Dataset
│   ├── good/                 # Images of normal bottles (209 PNGs)
│   └── defect/               # Images of defective bottles (63 PNGs)
│
├── models/                   # Saved Models and Artifacts
│   ├── bottle_resnet18.pth   # The trained ResNet18 PyTorch model weights
│   └── reference_bottle.npy  # The median reference image used for classical detection
│
├── notebooks/                # Experimental & Exploratory Work
│   ├── 01_classical_method.ipynb 
│   └── 02_cnn_resnet18.ipynb
│
├── report/                   # Project Documentation
│   ├── mini_project_report.tex 
│   └── mini_project_report.pdf
│
├── results/                  # Auto-Generated Visualizations & Metrics
│   └── fig_*.png             # Figures (3.1 to 7.4) used in the report
│
├── space_classical/          # Hugging Face Space (Classical) deployment package
├── space_cnn/                # Hugging Face Space (Deep Learning) deployment package
│
├── src/                      # Core Implementation Logic
│   ├── classical_detection.py
│   ├── train_resnet18.py     
│   └── test_resnet18.py      
│
└── generate_figures.py       # Orchestration script to generate all report figures
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### 1. Installation

```bash
git clone https://github.com/your-username/industrial-defect-detection.git
cd industrial-defect-detection
pip install -r requirements.txt
```

### 2. Run the Premium Gradio Demos

Experience the beautifully designed web interfaces directly on your machine:

```bash
# Classical method demo
python app/app_classical.py

# CNN method demo
python app/app_cnn.py
```
*Note: Ensure you have generated the reference image and trained the CNN model first, or use the pre-provided files in the `models/` directory.*

### 3. Generate Report Figures

Run the automated script to generate all visualization plots, mockups, and metrics for the report into the `results/` folder:
```bash
python generate_figures.py
```

### 4. Train the CNN Model

```bash
python src/train_resnet18.py
```

---

## 📊 Results & Performance

Based on our extensive testing using the MVTec AD dataset:

| Metric | Classical Method | Deep Learning (ResNet18) |
|--------|------------------|--------------------------|
| **Accuracy** | ~85.0% | **95.1%** |
| **Precision** | ~80.5% | **97.0%** |
| **Recall** | ~89.2% | **91.0%** |
| **F1-Score** | ~84.6% | **93.9%** |
| **Inference Time** | **<5 ms** | ~12.3 ms (GPU) |

<div align="center">
  <img src="results/fig_5_1_accuracy_evolution.png" alt="Accuracy Evolution" width="48%">
  <img src="results/fig_5_3_confusion_matrix.png" alt="Confusion Matrix" width="48%">
</div>

---

## 🔬 Methodology

### Classical Computer Vision
1. **Reference Image Creation**: Computes the median of all good samples to create a baseline.
2. **Comparison**: Compares test images to the reference using Absolute Pixel Difference and Structural Similarity Index (SSIM).
3. **Preprocessing**: Employs histogram equalization for robust lighting normalization.
4. **Segmentation**: Uses Gaussian Blur, Otsu thresholding, and morphological operations (Open/Close) to isolate anomalies.
5. **Scoring**: Calculates an anomaly score based on the total active pixels in the defect mask.

### Deep Learning (ResNet18)
1. **Transfer Learning**: Utilizes an ImageNet-pretrained ResNet18 architecture.
2. **Fine-Tuning**: Unfreezes `layer4` and replaces the fully connected head for binary classification.
3. **Augmentation**: Employs rotations, horizontal flips, color jittering, and random erasing to prevent overfitting.
4. **Evaluation**: Evaluated using a strict stratified 70/15/15 split with Early Stopping and LR Scheduling.

---

## 🎥 Hugging Face Demos

The project is packaged for easy deployment to Hugging Face Spaces. The code for these deployments is completely isolated in `space_classical/` and `space_cnn/`.


---

## 👤 Author

**Lahlaoui Abdessamad**  
*Mini-project for AI in Industrial Environments*