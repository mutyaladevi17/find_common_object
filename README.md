# Find_Common_Object: Explainable AI for Common Object Discovery

## Overview

**Find_Common_Object** is a CNN-based Explainable AI model implementing **Prototypical Part Networks (ProtoPNet)** to automatically discover and localize common objects within a target image class. The model learns discriminative prototypes that represent the shared visual patterns across target images while distinguishing them from background (non-target) images.

### Key Features

- **Explainable AI**: Provides interpretable visualizations of which image regions are important for classification decisions
- **Prototype-Based Learning**: Learns human-interpretable prototypical parts that appear in target images
- **Automatic Localization**: Identifies the spatial location of common objects through prototype projection
- **Dual-Class Learning**: Trained on target images (containing common object) and non-target images (background/distractors)

---

## Problem Statement

Given a set of images, identify and localize the common object that appears across all images in a target class, while learning to distinguish it from background images. Traditional black-box deep learning models cannot easily explain which parts of images influenced their decisions.

### Dataset Structure
Train/Test/Push Datasets/
```
Project/
├── data/
│   ├── train/test/postp
│   │   ├── targets/
│   │   │   ├── image_1.jpg
│   │   │   ├── image_2.jpg
│   │   │   ├── ...
│   │   └── non-targets/
│   │   │   ├── bg_1.jpg
│   │   │   ├── bg_2.jpg
│   │   │   ├── ...
├── models/
│   └── checkpoint.pth
└── results/
    ├── logs/
    └── outputs/
```

---

## Model Architecture

The model is based on **Prototypical Part Networks (ProtoPNet)**, which provides interpretability through explicit prototype learning:

### Architecture Components

1. **Feature Extractor** (`model.py`)
   - Convolutional base network
   - Extracts spatial feature maps from input images

2. **Add-on Layers** (`model.py`)
   - Learns task-specific transformations of extracted features
   - Bridges between generic features and prototype space

3. **Prototype Vectors** (`model.py`)
   - Learnable vectors representing visual patterns
   - Initialized during training, projected onto actual image patches (push operation)

4. **Classification Layer** (`model.py`)
   - Computes similarity scores between image patches and prototypes
   - Makes final class predictions based on similarity scores

---

## Training Pipeline

### 1. **Initialization** (`training.py`)
- Creates data loaders for training, push (prototype projection), and test sets
- Initializes ProtoPNet model and multiple specialized optimizers
- Sets up logging and results directories

### 2. **Warm-up Phase** (Optional)
- Freezes feature extractor weights
- Trains only add-on layers and prototypes
- Stabilizes learning before joint training

### 3. **Joint Training Phase**
- Trains all components together: features, add-on layers, and prototypes
- Uses class-specific loss with:
  - **Clustering loss**: Keeps image patches close to class prototypes
  - **Separation loss**: Pushes non-class prototypes away from image patches
  - **L1 regularization**: Encourages interpretability

### 4. **Prototype Projection (Push)** (`push.py`)
- Periodic operation that updates prototype vectors
- For each prototype, finds the nearest patch in training data
- Replaces prototype with the actual image patch
- Creates interpretable prototypes from real image data
- Generates visualization artifacts (bounding boxes, heatmaps)

### 5. **Post-Push Stabilization** (Optional)
- Fine-tunes prototypes after push operation
- Ensures stability and maintains learned discriminative properties

### 6. **Last-Layer Fine-tuning** (Optional)
- Optimizes only the final classification layer
- Adjusts decision boundaries after prototype stabilization

### 7. **Analysis & Post-processing** (Per Push Epoch)
- **Nearest Patch Analysis** (`training_analysis.py`)
  - Identifies top-k image patches nearest to each prototype
  - Saves across train, test, and post-processing datasets
  - Documents which images contribute to each prototype
  
- **Comprehensive Post-processing** (`postprocessing.py`)
  - Visualizes distance distributions between patches and prototypes
  - Analyzes prototype coverage across classes
  - Computes prototype diversity metrics
  - Generates grid visualizations of prototypes and nearest matches

---

## File Structure & Dependencies

| File | Purpose |
|------|---------|
| `training.py` | Main training pipeline orchestrator |
| `model.py` | ProtoPNet architecture definition |
| `train_and_test.py` | Training loop and evaluation routines |
| `push.py` | Prototype projection (push) mechanism |
| `training_analysis.py` | Nearest patch analysis and visualization |
| `postprocessing.py` | Comprehensive post-training analysis |
| `image_preprocessing.py` | Data loading and image transformations |
| `datasetmanager.py` | Dataset handling utilities |
| `helper.py` | Utility functions (saving, logging, etc.) |
| `features.py` | Feature extractor configurations |
| `receptive_field.py` | Receptive field calculations |
| `settings.py` | Global configuration and hyperparameters |

---

## Output Artifacts

After training, the Results/ directory contains:

- Prototype Visualizations: Images of learned prototypes
- Nearest Patches: Top matching Images with highlighted patches corresponding to each prototype
- Bounding Boxes: Spatial localization of prototypes in images
- Analysis Plots: Distance distributions, coverage metrics, diversity scores
- Model Checkpoints: Saved model states at key training phases

## Explainability & Interpretation
The model provides interpretability in several ways:

- Visual Prototypes: Each prototype is a real image patch, not abstract weights
- Nearest Neighbor Explanation: See which training images activated each prototype
- Spatial Localization: Bounding boxes show where prototypes appear in an image
- Distance-Based Decision: Classification relies on interpretable similarity scores
- Coverage Analysis: Understand which prototypes are important for each class

### Example Interpretation:
- "Image X is classified as 'target' because it contains a patch with a similarity score > 5 (high-similarity regions) to prototypes 1 and 2."
- "Prototype 3 represents the background object as it appears in 89% of non-target images."

## Key Hyperparameters
|Parameter|	Impact |
|------|---------|
|num_prototypes	|Around 2 - 5|
|push_epochs|	Frequency of making prototypes interpretable|
|coefs['clst'] / coefs['sep']|	Balance between grouping and separating classes|
|joint_optimizer_lrs|	Learning rates for different components|
|num_warm_epochs|	Stability of initial training|

## Requirements
- Python 3.8+
- PyTorch 1.9+
- torchvision
- NumPy, PIL, Matplotlib
-  (Optional) CUDA for GPU acceleration

## Results & Metrics
The model tracks:

- Classification Accuracy: Overall model performance
- Prototype Diversity: Pairwise distances between prototypes
- Prototype Coverage: How many images each prototype activates in
- Distance Distributions: Visualization of patch-to-prototype distances
- Interpretability Score: How well prototypes explain decisions

## References
Prototypical Part Networks (ProtoPNet)

Chen, C., Li, O., Tao, D., Barnett, A., Rudin, C., & Su, J. U. (2019)
"This Looks Like That: Deep Learning for Interpretable Image Recognition"
Advances in Neural Information Processing Systems (NeurIPS)
