# Dataset Information

## Overview
This directory contains the dataset for potato disease classification. The dataset is stored in Google Drive and can be accessed and downloaded using the instructions below.

## Dataset Structure

The dataset should be organized as follows:

```
data/
├── train/
│   ├── severe/
│   │   ├── image001.jpg
│   │   ├── image002.jpg
│   │   └── ...
│   ├── not_severe/
│   │   ├── image001.jpg
│   │   └── ...
│   ├── Healthy/
│   │   └── ...
│   └── cannot_control/
│       └── ...
│
└── val/
    ├── severe/
    ├── not_severe/
    ├── Healthy/
    └── cannot_control/
```


## Image Specifications

- **Format**: JPG/PNG
- **Original Resolution**: Varies (automatically resized to 224×224 during training)
- **Color Space**: RGB
- **File Size**: Typically 50-500 KB per image

## Disease Information

### not_severe (*Alternaria solani*)
- **Symptoms**: Dark brown spots with concentric rings (target-like pattern) on older leaves
- **Conditions**: Warm temperatures (24-29°C) and high humidity
- **Impact**: Can reduce yield by 20-30% if untreated; affects leaves, stems, and tubers

### severe (*Phytophthora infestans*)
- **Symptoms**: Water-soaked lesions on leaves, white fuzzy fungal growth on undersides, brown/black decay
- **Conditions**: Cool (10-25°C), moist conditions with leaf wetness
- **Impact**: Can destroy entire crop within 7-14 days; caused the Irish Potato Famine (1845-1852)

### Healthy
- **Characteristics**: Green leaves with no visible disease symptoms
- **Importance**: Provides baseline for comparison; represents optimal plant condition

### cannot control


## Data Preprocessing

Before training, images undergo the following preprocessing:

1. **Resizing**: All images resized to 224×224 pixels
2. **Normalization**: Pixel values scaled from [0, 255] to [0, 1] range
3. **Color Space**: RGB (3 channels)

## Data Augmentation (Training Only)

To prevent overfitting and improve model generalization:

- **Rotation**: Random rotation up to ±30 degrees
- **Translation**: Random horizontal/vertical shifts up to 20%
- **Shear**: Random shearing transformation up to 20%
- **Zoom**: Random zoom in/out up to 20%
- **Flip**: Random horizontal flipping (vertical flipping disabled as unrealistic)
- **Brightness**: Random brightness adjustment (80%-120% of original)
- **Fill Mode**: Nearest-neighbor interpolation for edge pixels

**Note**: No augmentation is applied to the validation set to maintain realistic evaluation.

## Data Splits

- **Training Set**: 80% of total data
  - Used for model learning and weight updates
  - Augmentation applied during training
  
- **Validation Set**: 20% of total data
  - Used for hyperparameter tuning and model selection
  - No augmentation applied
  - Evaluated after each epoch

**Splitting Method**: Stratified random split to maintain class distribution proportions

## Class Imbalance Handling

If your dataset has imbalanced classes (e.g., 1000 healthy images but only 200 late blight images):

1. **Class Weights** (implemented in training code):
   ```python
   class_weights = {
       0: total / (n_classes * count_class_0),
       1: total / (n_classes * count_class_1),
       # etc.
   }
   ```
   This automatically gives higher importance to minority classes during training.

2. **Alternative Strategies** (not currently implemented):
   - Oversampling minority classes
   - Undersampling majority classes
   - SMOTE (Synthetic Minority Over-sampling Technique)

## Dataset Source and Access

- **Storage Location**: Google Drive
- **Drive Path**: `/MyDrive/research_final/`
- **Access**: [Private]
- **Dataset Owner**: [supunsampath259@gmail.com]
- **Collection Method**: ["Images collected from field surveys"]
- **Collection Date**: [02/2025 to 06/2025]
- **Collection Location**: [Seethaeliya Potato Reasearch centre]

## Google Drive Folder Structure

Your Google Drive should have this structure:
```
MyDrive/
└── research_final/
    ├── train/
    │   ├── Early_Blight/ (folder with images)
    │   ├── Late_Blight/ (folder with images)
    │   ├── Healthy/ (folder with images)
    │   └── [Class_4]/ (folder with images)
    └── val/
        ├── Early_Blight/ (folder with images)
        ├── Late_Blight/ (folder with images)
        ├── Healthy/ (folder with images)
        └── [Class_4]/ (folder with images)
```


## Data Quality Notes

- All images manually verified for correct labeling
- Images with ambiguous symptoms excluded
- Multiple disease symptoms in single image handled by [choosing primary disease / exclusion / multi-label approach]
- Image quality criteria:
  - Minimum resolution: 224×224 pixels
  - Clear focus on affected area
  - Adequate lighting
  - No excessive blur or noise


## Contact

For dataset access requests or questions:
- **Email**: [vikumchaminda2001@gmail.com]


