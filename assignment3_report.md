# Assignment 3 Report — 102 Flowers Image Classification

## Overview
Assignment 3 addresses the image modality by training a transfer-learning pipeline on the **102 Category Flower Dataset** from the University of Oxford’s Visual Geometry Group (VGG). The goal is to classify photographs into 102 distinct flower species while documenting the end-to-end computer-vision workflow.

## Dataset & Resources
- **Image data:** `data/102flowers/jpg/` (8,189 JPEG images).
- **Annotations:**
  - `imagelabels.mat` — 1-based class labels for each image.
  - `setid.mat` — Official train/validation/test splits.
- **Optional assets:** `distancematrices102.mat`, `102segmentations/` (useful for advanced research but not required for this assignment).
- **Class names:** Notebook falls back to generic `Class_001`…`Class_102` if `class_names.json` is absent.

## Data Preparation
- **Splitting logic:**
  - Uses official splits from `setid.mat`; if the validation set is missing, the notebook derives a stratified 15% split from the training partition.
  - Resulting datasets are wrapped in `tf.data` pipelines with caching, batching, and prefetching.
- **Preprocessing & augmentation:**
  - Images decoded and resized to 224×224.
  - Pixel values normalized to `[0, 1]`.
  - Augmentations applied to the training set: random flips, brightness/contrast/saturation jitter to improve generalisation.

## Model Architecture
- **Backbone:** `EfficientNetB0` (ImageNet pretrained), used as a frozen feature extractor.
- **Head:** Global average pooling → dropout (0.3) → dense softmax layer for 102 classes.
- **Loss & Metrics:** Sparse categorical cross-entropy, accuracy, and top-3 accuracy.
- **Callbacks:** Early stopping, learning-rate scheduling, and best-model checkpointing.

## Training & Evaluation
- **Training regime:** 12 epochs (can be extended); backbone remains frozen for fast convergence.
- **Validation trajectory:** Rapid improvement during first four epochs, reaching ≈0.79 validation accuracy before plateauing.
- **Test results:**
  - **Accuracy:** 0.8445
  - **Top-3 accuracy:** 0.9297
  - **Loss:** 0.8960
- **Classification report:** Reveals strong performance on majority classes (precision/recall >0.9). Performance dips on rarer classes with limited samples, highlighting the class-imbalance challenge.
- **Visual diagnostics:** Confusion matrix and sample prediction grids help identify commonly confused species and qualitative strengths.

## Key Takeaways
1. Transfer learning delivers strong baselines even without unfreezing the backbone; top-3 accuracy above 92% demonstrates the power of pretrained vision models.
2. The official dataset splits simplify experimentation and ensure comparability with published research.
3. Class imbalance remains the dominant source of error: classes with 40 images are harder to model than those with >200 examples.
4. Data pipeline design (augmentation + `tf.data`) keeps GPU utilisation high and training stable.

## Recommendations & Future Work
- **Fine-tuning:** Unfreeze the deeper EfficientNet blocks for a second training phase with a lower learning rate to capture dataset-specific features.
- **Regularisation:** Explore label smoothing, mixup, or CutMix to further reduce overfitting on minority classes.
- **Class names:** Create a `class_names.json` mapping to human-readable flower names for stakeholder-friendly reporting.
- **Deployment:** Export the model to TensorFlow Lite or ONNX to support mobile or web inference; combine with a top-k explanation interface for interactive demos.
- **Optional segmentation data:** The provided segmentation masks open the door to localisation tasks (e.g., multi-task learning with classification + segmentation).

Assignment 3 completes the suite of course projects by demonstrating how to handle large-scale image datasets, apply modern transfer-learning practices, and interpret high-dimensional model outputs in a reproducible notebook.

