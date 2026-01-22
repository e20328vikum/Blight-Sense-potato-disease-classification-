# Blight-Sense-potato-disease-classification-
Deep Learning model for detecting diseases in potato plants using MobileNetV2 and transfer learning

# Potato Disease Classification using Deep Learning

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

A deep learning-based system for automated detection and classification of potato plant diseases using transfer learning with MobileNetV2 architecture.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Overview

This project implements a convolutional neural network (CNN) for classifying diseases in potato plants. The model uses transfer learning with MobileNetV2 pre-trained on ImageNet, fine-tuned for potato disease detection. The system can identify four different classes of potato plant conditions.

### Diseases Detected
1. **Severe**
2. **Not severe** 
3. **Healthy**
4. **Cannot control**

## Features

- **Transfer Learning**: Leverages MobileNetV2 pre-trained weights for efficient training
- **Data Augmentation**: Extensive augmentation pipeline to prevent overfitting
- **Class Balancing**: Automatic computation of class weights for imbalanced datasets
- **HSV Color Segmentation**: Optional preprocessing for plant isolation
- **Edge Detection**: Canny edge detection for enhanced feature extraction
- **Comprehensive Evaluation**: Confusion matrix and classification reports
- **Lightweight Model**: MobileNetV2 architecture suitable for deployment on edge devices

## Dataset

### Dataset Structure
```
data/
├── train/
│   ├── Severe/
│   ├── Not_severe/
│   ├── Healthy/
│   └── Cannot_control/
└── val/
    ├── Severe/
    ├── Not_severe/
    ├── Healthy/
    └── Cannot_control/
```

### Dataset Information
- **Source**: [custom collection by using samsung note 10 camera]
- **Total Images**: 800
- **Image Resolution**: 224×224 pixels (resized)
- **Format**: JPG/PNG
- **Split**: 80% training, 20% validation

### Download Dataset
```bash
# Add instructions for downloading your dataset
# Option 1: From Google Drive
# Option 2: From Kaggle
# Option 3: Direct link
```

## Model Architecture

### Base Model: MobileNetV2
- **Pre-trained on**: ImageNet (1.2M images, 1000 classes)
- **Input Shape**: 224×224×3
- **Trainable Layers**: Last 20 layers unfrozen for fine-tuning
- **Parameters**: ~2.2M trainable parameters

### Custom Classification Head
```
GlobalAveragePooling2D
    ↓
Dense(256, activation='relu', L2=0.001)
    ↓
Dropout(0.5)
    ↓
Dense(4, activation='softmax')
```

### Key Techniques
- **Transfer Learning**: Fine-tuning pre-trained MobileNetV2
- **L2 Regularization**: Weight decay of 0.001
- **Dropout**: 50% dropout rate to prevent overfitting
- **Class Weighting**: Handles imbalanced datasets
- **Adam Optimizer**: Learning rate of 0.0001

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- Google Colab account (for cloud training)

### Local Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/potato-disease-classification.git
cd potato-disease-classification
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Google Colab Installation

Simply upload the notebook to Google Colab and run:
```python
!pip install -r requirements.txt
```

## Usage

### Training the Model

#### Option 1: Using Jupyter Notebook
```bash
jupyter notebook notebooks/02_model_training.ipynb
```

#### Option 2: Using Python Script
```bash
python src/train.py --train_dir data/train --val_dir data/val --epochs 25 --batch_size 32
```

### Making Predictions

#### Single Image Prediction
```python
from src.predict import predict_image

result = predict_image('path/to/potato_leaf.jpg', model_path='models/potato_disease_model.h5')
print(f"Predicted Class: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

#### Batch Prediction
```python
from src.predict import predict_batch

results = predict_batch('path/to/image_folder/', model_path='models/potato_disease_model.h5')
```

### Evaluating the Model
```bash
python src/evaluate.py --model_path models/potato_disease_model.h5 --test_dir data/val
```

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| **Training Accuracy** | 80.84% |
| **Validation Accuracy** | 59.58% |
| **Training Loss** | 0.8641 |
| **Validation Loss** | 1.6192 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| cannot_control | [68%] | [83%] | [75%] | [c60] |
| healthy | [81%] | [65%] | [72%] | [60] |
| not_severe | [41%] | [22%] | [28%] | [60] |
| severe | [40%] | [57%] | [47%] | [60] |

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)



## Project Structure

```
potato-disease-classification/
│
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation script
├── LICENSE                      # MIT License
│
├── notebooks/                   # Jupyter notebooks
│   ├── blight_sense.ipynb
│   
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py    # Image preprocessing and segmentation
│   ├── model.py                 # Model architecture definition
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   └── predict.py               # Inference script
│
├── models/                      # Saved model files
│   └── potato_disease_model.h5
│
├── data/                        # Dataset directory
│   ├── train/
│   ├── val/
│   └── sample_images/
│
├── results/                     # Training results and visualizations
│   ├── confusion_matrix.png
│   
│
├── docs/                        # Additional documentation
│   ├── model_architecture.md
│   ├── dataset_info.md
│   └── deployment_guide.md
│
└── tests/                       # Unit tests
    ├── test_preprocessing.py
    └── test_model.py
```

## Technical Details

### Data Augmentation
- Rotation: ±30 degrees
- Width/Height Shift: 20%
- Shear Transformation: 20%
- Zoom Range: 20%
- Horizontal Flip: Enabled
- Brightness Variation: 80%-120%

### Image Preprocessing
1. **Color-based Segmentation**: HSV color space filtering
2. **Edge Detection**: Canny edge detection with thresholds (80, 150)
3. **Morphological Operations**: Closing operation to fill gaps
4. **Normalization**: Pixel values scaled to [0, 1]

### Training Configuration
- **Optimizer**: Adam (lr=0.0001)
- **Loss Function**: Categorical Cross-Entropy
- **Batch Size**: 32
- **Epochs**: 25
- **Class Weights**: Computed automatically based on class distribution


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Dataset**: Real dataset created by AG18 student of faculty of Agricylture, University of Peradeniya
- **MobileNetV2**: Howard et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks" (2018)
- **TensorFlow/Keras**: Google Brain Team


## Contact

**Vikum** - [vikumchaminda2001@gmail.com](mailto:vikumchaminda2001.com)

Project Link: [https://github.com/e20328vikum/Blight-Sense-potato-disease-classification-](https://github.com/e20328vikum/Blight-Sense-potato-disease-classification-)

## Future Improvements

- [ ] Deploy model as REST API using Flask/FastAPI
- [ ] Create mobile application using TensorFlow Lite
- [ ] Implement real-time detection using webcam
- [ ] Add more disease classes
- [ ] Experiment with other architectures (EfficientNet, ResNet)
- [ ] Implement explainability (Grad-CAM visualization)
- [ ] Create web interface using Streamlit

## Citation


```bibtex
@misc{potato_disease_classifier,
  author = {Vikum Chaminda Rathnaweera, Supun Sampath Rathnaweera},
  title = {Potato Disease Classification using Deep Learning},
  year = {2025},
  url = {https://github.com/e20328vikum/Blight-Sense-potato-disease-classification-}
}
```

---

**Note**: This is an educational/research project. For agricultural decision-making, consult with qualified agronomists and plant pathologists.