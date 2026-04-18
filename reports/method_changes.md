# Methodological Strategy: Enhancing 2D Object Detection

This document outlines the specific methodological configurations implemented to transition a generalized Baseline Object Detection model into a domain-specific, high-precision architecture.

## 1. Domain-Aligned Dataset Integration
- **Modification**: The baseline model was trained strictly on an 850-image subset selectively curated from the COCO 2017 dataset (`data/processed/coco_indoor_4cls`). The improved model architecture incorporated a merged training set (`data/processed/merged_trainval`), introducing 157 custom-sourced, manually annotated images.
- **Rationale**: The core objective is to optimize a 2D object detector for complex indoor items (backpacks, bottles, chairs, and laptops). General datasets often fail to capture the specific occlusion and lighting profiles of targeted indoor photography. Injecting exclusively curated indoor imagery directly into the training pipeline seamlessly aligns the mathematical feature representation pool with the authentic target domain.
- **Expected Effect**: A marked reduction in False Negative predictions within the specific layout domain, resulting in substantially higher evaluation confidence when predicting on the isolated testing dataset.

## 2. Spatial Refinement via Augmentation Truncation (Mosaic Modification)
- **Modification**: The hyperparameter `--close-mosaic 15` was introduced to the improved training execution.
- **Rationale**: The chosen architecture inherently utilizes "Mosaic" dataloading, stitching multiple random images into complex collages to establish scale invariance. While optimal for contextual mapping in early epochs, heavily distorted sub-borders frequently impair precise bounding box localization in the final stages of gradient descent. Disabling this mosaic assembly for the final 15 epochs permits the network to solidify exact coordinate representations on natural, undistorted geometries.
- **Expected Effect**: Measurable increases in precision metrics (specifically mAP@50-95) due to tighter spatial bounding box convergence.

## 3. High-Resolution Ingestion
- **Modification**: The input tensor scale was increased from `imgsz=640` (Baseline) to `imgsz=800` (Improved).
- **Rationale**: Objects such as bottles and backpacks in authentic indoor settings are frequently small, partially occluded, or located deep in the image background. Supplying the initial convolutional layers with a larger pixel array yields denser spatial information, assisting the network in preventing pixelation noise from obscuring microscopic feature sets.
- **Expected Effect**: Augmented recall rates for tiny or distant objects, enabling the detection of background items that the baseline architecture previously failed to process.

## 4. Extended Iterative Dataloading
- **Modification**: The total learning iterations were expanded from `epochs=50` to `epochs=100`.
- **Rationale**: The integration of highly specific domain geometry combined with untethered bounding box analysis required a significantly longer learning phase to properly adjust to the new variance.
- **Expected Effect**: Extended optimization periods permit the weights to thoroughly map the introduced data without stalling in superficial local minima.

## 5. Fine-Tuning Constraints (Gradient Freezing)
- **Modification**: The parameter `--freeze 10` was explicitly declared, functionally freezing the first 10 foundational convolutional layers of the underlying neural backbone.
- **Rationale**: The initial layers of generalized CNNs act as primary shape-extractors (detecting universal edges, corners, and texturing). Destroying or overwriting these globally effective representations is strictly detrimental. Freezing the basic backbone intentionally diverts backpropagation gradients uniquely into the final "detection heads," enabling rapid classification adaptation without prompting catastrophic forgetting of baseline mathematical shapes.
- **Expected Effect**: Accelerated loss convergence and enhanced stability against overfitting upon the heavily constrained 157-image custom augmentation set.
