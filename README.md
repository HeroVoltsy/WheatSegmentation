# Global Wheat Head Segmentation (GWHS)

**Towards Spikelet Counting and Fusarium Detection on a Smartphone**

## Overview

Global Wheat Head Segmentation (GWHS) is a computer vision project exploring lightweight, data-efficient machine learning approaches for automated wheat phenotyping.

The project aims to develop an accessible system capable of identifying and segmenting wheat organs from field images, establishing the foundation for downstream applications such as spikelet counting, Fusarium-related visual assessment, and smartphone-based agricultural diagnostics.

The initial implementation focuses on semantic segmentation using publicly available wheat datasets, combining pretrained deep visual representations with classical machine learning to reduce computational requirements.

## Objectives

- Develop a semantic segmentation pipeline for wheat organs.
- Identify wheat heads, stems, leaves, and background regions.
- Investigate lightweight alternatives to computationally expensive end-to-end deep learning.
- Establish a foundation for downstream spikelet counting.
- Explore future visual detection of Fusarium-related symptoms.
- Work towards accessible smartphone-based inference.

## Datasets

The initial prototype integrates two complementary datasets:

| Dataset | Purpose | Annotation |
|---|---|---|
| Global Wheat Head Detection (GWHD) | Wheat-head localization | Bounding boxes |
| Global Wheat Head Segmentation (GWFSS) | Wheat-organ segmentation | Semantic masks |

GWHD provides object localization annotations, while GWFSS provides pixel-level semantic segmentation annotations.

**Important:** The current datasets do not provide spikelet-level ground truth. Consequently, spikelet counting and Fusarium detection are considered downstream research directions rather than validated capabilities of the initial model.

## Methodology

The initial modeling approach combines pretrained convolutional representations with classical machine learning.

### Feature extraction

- Use an ImageNet-pretrained ResNet50 backbone.
- Extract intermediate spatial features from `conv2_block3_out`.
- Upsample intermediate representations to the target segmentation resolution.
- Concatenate pretrained visual features with RGB image channels.

### Pixel-level classification

- Construct pixel-level feature representations.
- Apply class-aware sampling to address segmentation class imbalance.
- Train a LightGBM classifier for semantic pixel classification.
- Reconstruct predictions into full-resolution segmentation masks.

### Target classes

The initial segmentation task considers four classes:

| Class ID | Class |
|---|---|
| 0 | Background |
| 1 | Head |
| 2 | Stem |
| 3 | Leaf |

### Evaluation

The segmentation pipeline will be evaluated using:

- Intersection over Union (IoU)
- Mean Intersection over Union (mIoU)
- Dice coefficient
- Per-class segmentation performance
- Confusion matrices

Validation will be conducted at the image level, with attention to class imbalance and generalization.

## Project Structure

```text
WheatSegmentation/
│
├── project_1_wheat/
│   ├── gwfss_segmentation/
│   │   ├── images/
│   │   └── annotations/
│   │
│   └── gwhd_detection/
│
├── scripts/
│   ├── 01_data_acquisition.sh
│   ├── data_acquisition.sh
│   ├── 02_preprocessing_eda.py
│   └── 04_prepare_training.py
│
├── outputs/
│   ├── gwhd/
│   ├── eda/
│   ├── processed/
│   └── models/
│
├── notebooks/
│   └── training.ipynb
│
└── README.md
```

## Current Development Status

- [x] Initial dataset acquisition
- [x] GWHD bounding-box annotation extraction
- [x] GWFSS image and mask inspection
- [x] Initial dataset exploration
- [x] Four-class segmentation formulation
- [x] Initial modeling architecture selection
- [ ] Finalize segmentation preprocessing
- [ ] Train LightGBM segmentation model
- [ ] Evaluate segmentation performance
- [ ] Develop lightweight inference interface
- [ ] Investigate downstream spikelet counting
- [ ] Explore Fusarium-related visual detection

## Technology Stack

- Python
- PyTorch / TensorFlow
- ResNet50
- LightGBM
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Research Direction

The broader research direction is to investigate whether pretrained visual representations combined with computationally efficient classical machine learning can provide practical wheat-organ segmentation without requiring extensive end-to-end deep learning training.

The long-term vision is an accessible smartphone-based phenotyping system that can support agricultural monitoring and wheat health assessment.

## Acknowledgments

Developed as part of the BioHackathon Germany Global Wheat Head Segmentation project.

Dataset contributions:
- Global Wheat Head Detection (GWHD)
- Global Wheat Head Segmentation (GWFSS)

## License

Dataset licenses and attribution requirements should be respected independently. Project licensing will be specified once the implementation and redistribution requirements have been finalized.
