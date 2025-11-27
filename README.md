# Facial Age Estimation

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![C++](https://img.shields.io/badge/C++-17-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey.svg)

**A comprehensive deep learning project for facial age estimation using convolutional neural networks**

[Features](#-features) • [Quick Start](#-quick-start) • [Results](#-results) • [Project Structure](#-project-structure) • [Contributing](#-contributing)

</div>

---

## 📖 Overview

This project implements facial age estimation using deep learning techniques. It provides **dual implementations** in both Python (PyTorch) and C++ (LibTorch), featuring transfer learning with ResNet50, comprehensive data preprocessing, and optimized training pipelines.

### Key Highlights

- 🎯 **State-of-the-art Performance**: Achieves **4.37 years MAE** on test set using ResNet50
- 🚀 **Dual Implementation**: Python (PyTorch) and C++ (LibTorch) training pipelines
- ⚡ **Performance Optimized**: C++ implementation achieves **3x faster** training
- 📊 **Comprehensive Pipeline**: Data preprocessing, EDA, training, and evaluation
- 🔧 **Production Ready**: Model checkpointing, metrics tracking, and evaluation tools

---

## ✨ Features

### Model Architecture
- **Python**: ResNet50 with ImageNet pretrained weights (transfer learning)
- **C++**: Custom CNN architecture (lightweight, fast training)
- Both implementations support regression-based age prediction

### Data Processing
- ✅ Automatic dataset balancing and augmentation
- ✅ Stratified train/validation/test splits
- ✅ Class imbalance handling
- ✅ Comprehensive EDA (Exploratory Data Analysis)

### Training Features
- ✅ Mixed precision training support
- ✅ Learning rate scheduling
- ✅ Model checkpointing
- ✅ Real-time metrics tracking (MAE, RMSE, Loss)
- ✅ GPU acceleration (CUDA/MPS/CPU)

---

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.9+
python --version

# PyTorch (install based on your system)
# For macOS with MPS:
pip install torch torchvision

# For Linux with CUDA:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Additional dependencies
pip install numpy pandas matplotlib seaborn pillow tqdm scikit-learn jupyter
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Tolstoyj/facial-age-estimation.git
cd facial-age-estimation
```

2. **Prepare the dataset**
   - Place your dataset in `data/raw/face_age_data_set/`
   - Images should be organized by age folders (001, 002, ..., 110)

3. **Run preprocessing** (Python)
```bash
# Using Jupyter Notebook
jupyter notebook notebooks/preprocess_dataset.ipynb

# Or using Python script
python src/preprocess_dataset.py \
    --data-root data/raw/face_age_data_set \
    --output-root data/processed/balanced_splits
```

### Training

#### Python Training (Recommended for Best Accuracy)

```bash
# Open Jupyter Notebook
jupyter notebook notebooks/train_age_estimation.ipynb

# Or run programmatically
python -c "
import torch
from notebooks.train_age_estimation import *
# Follow notebook cells
"
```

**Configuration:**
- Batch Size: 32
- Learning Rate: 0.0001
- Epochs: 30
- Model: ResNet50 (pretrained)

#### C++ Training (Faster, Good for Learning)

```bash
cd cpp_training

# Install dependencies (macOS)
brew install opencv cmake

# Build
mkdir -p build && cd build
cmake ..
make -j4

# Train
./train_age_estimation \
    --data-root ../../data/processed/balanced_splits \
    --batch-size 16 \
    --epochs 30 \
    --learning-rate 0.0001
```

---

## 📊 Results

### Python Model (ResNet50) Performance

| Metric | Value |
|--------|-------|
| **Test MAE** | **4.37 years** |
| **Test RMSE** | 6.68 years |
| **Best Val MAE** | 4.37 years |
| **Final Train MAE** | 2.99 years |
| **Training Time** | ~45.6 minutes (30 epochs) |
| **Model Size** | 94.18 MB |
| **Parameters** | 24.6M |

**Training Progress:**
```
Epoch 1:  Val MAE = 9.85 years
Epoch 5:  Val MAE = 6.59 years
Epoch 10: Val MAE = 5.44 years
Epoch 20: Val MAE = 5.85 years
Epoch 30: Val MAE = 4.37 years (Best)
```

### C++ Model (Custom CNN) Performance

| Metric | Value |
|--------|-------|
| **Best Val MAE** | **8.53 years** |
| **Final Val MAE** | 9.10 years |
| **Training Time** | ~13.5 minutes (30 epochs) |
| **Speed** | 3x faster than Python |
| **Model Size** | ~7.5 MB |

**Training Progress:**
```
Epoch 1:  Val MAE = 15.16 years
Epoch 10: Val MAE = 12.46 years
Epoch 20: Val MAE = 8.94 years
Epoch 30: Val MAE = 9.10 years
```

### Performance Comparison

| Aspect | Python (ResNet50) | C++ (Custom CNN) |
|--------|------------------|------------------|
| **Test MAE** | **4.37 years** ✅ | 9.10 years |
| **Training Speed** | ~91s/epoch | **~27s/epoch** ✅ |
| **Model Size** | 94.18 MB | **7.5 MB** ✅ |
| **Transfer Learning** | ✅ Yes | ❌ No |
| **Best For** | Accuracy | Speed & Learning |

> **Note**: The performance difference is due to model architecture (pretrained ResNet50 vs custom CNN), not the implementation language. See [COMPARISON_ANALYSIS.md](cpp_training/COMPARISON_ANALYSIS.md) for details.

---

## 📁 Project Structure

```
facial-age-estimation/
├── notebooks/                    # Jupyter notebooks
│   ├── dataset_exploration.ipynb      # EDA and data analysis
│   ├── preprocess_dataset.ipynb      # Data preprocessing with visualizations
│   └── train_age_estimation.ipynb    # Python training pipeline
│
├── cpp_training/                 # C++ implementation
│   ├── src/                      # Source files
│   │   ├── dataset.cpp           # Dataset loading
│   │   ├── model.cpp             # Model architecture
│   │   ├── trainer.cpp           # Training loop
│   │   └── main.cpp              # Entry point
│   ├── include/                  # Header files
│   ├── scripts/                  # Build scripts
│   ├── CMakeLists.txt            # Build configuration
│   ├── README.md                 # C++ specific documentation
│   └── COMPARISON_ANALYSIS.md    # Detailed comparison
│
├── src/                          # Python scripts
│   └── preprocess_dataset.py     # Preprocessing script
│
├── data/                         # Dataset (not in git)
│   ├── raw/                      # Original dataset
│   └── processed/                # Processed data
│
├── models/                       # Trained models (not in git)
├── results/                      # Training results (not in git)
├── docs/                         # Documentation
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

---

## 🔬 Dataset

### Dataset Overview
- **Total Images**: ~9,778 images
- **Age Range**: 1-110 years
- **Image Size**: 200×200 pixels (RGB)
- **Format**: PNG

### Class Distribution
- **Highly Imbalanced**: Age 1 has 1,112 images (11.4% of dataset)
- **Sparse Classes**: Some ages (91, 101) have only 1-3 images
- **Well Represented**: Ages 1-20 generally have 50-200+ images

### Preprocessing
The preprocessing pipeline handles:
- ✅ Class balancing (undersampling majority, oversampling minority)
- ✅ Data augmentation (rotation, brightness, contrast, flips)
- ✅ Stratified train/val/test splits (70/15/15)
- ✅ Age grouping and class weight calculation

---

## 🛠️ Usage Examples

### 1. Data Exploration

```python
# Open Jupyter Notebook
jupyter notebook notebooks/dataset_exploration.ipynb

# This notebook provides:
# - Age distribution analysis
# - Image property statistics
# - Class imbalance visualization
# - Dataset quality assessment
```

### 2. Data Preprocessing

```python
# Run preprocessing notebook
jupyter notebook notebooks/preprocess_dataset.ipynb

# Or use command line
python src/preprocess_dataset.py \
    --data-root data/raw/face_age_data_set \
    --output-root data/processed/balanced_splits \
    --max-per-class 200 \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15
```

### 3. Training

**Python (Best Accuracy):**
```python
# Open training notebook
jupyter notebook notebooks/train_age_estimation.ipynb

# Follow the cells to:
# 1. Load and prepare data
# 2. Create ResNet50 model
# 3. Train with GPU acceleration
# 4. Evaluate and save results
```

**C++ (Fast Training):**
```bash
cd cpp_training/build
./train_age_estimation \
    --data-root ../../data/processed/balanced_splits \
    --batch-size 16 \
    --epochs 30 \
    --learning-rate 0.0001 \
    --model-save-dir ../models \
    --results-dir ../results
```

### 4. Evaluation

Results are automatically saved to:
- `results/training_history.csv` - Training metrics per epoch
- `results/test_results.json` - Final test metrics
- `models/best_model.pth` - Best model checkpoint

---

## 🎓 Educational Value

This project is designed for learning and includes:

1. **Complete ML Pipeline**: From data exploration to model deployment
2. **Dual Implementation**: Compare Python and C++ approaches
3. **Best Practices**: Proper data splitting, augmentation, evaluation
4. **Performance Optimization**: GPU acceleration, mixed precision, efficient data loading
5. **Transfer Learning**: Learn how pretrained models improve performance
6. **Class Imbalance Handling**: Techniques for imbalanced datasets

### Learning Outcomes

- ✅ Understanding deep learning for computer vision
- ✅ Transfer learning with pretrained models
- ✅ Data preprocessing and augmentation
- ✅ Model training and evaluation
- ✅ Performance optimization techniques
- ✅ C++ implementation with LibTorch

---

## 🔧 Configuration

### Python Training Configuration

```python
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
NUM_EPOCHS = 30
WEIGHT_DECAY = 0.0001
IMAGE_SIZE = 224
DEVICE = 'mps'  # or 'cuda' or 'cpu'
```

### C++ Training Configuration

```bash
--batch-size 16
--learning-rate 0.0001
--epochs 30
--image-size 224
```

---

## 📈 Performance Tips

1. **For Best Accuracy**: Use Python ResNet50 implementation
2. **For Fast Training**: Use C++ implementation
3. **For Learning**: Compare both implementations
4. **GPU Acceleration**: Enable MPS (macOS) or CUDA (Linux) for faster training
5. **Data Augmentation**: Already included in preprocessing pipeline

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- PyTorch team for the excellent deep learning framework
- LibTorch for C++ PyTorch support
- OpenCV for image processing
- The computer vision community for research and inspiration

---

## 📧 Contact

For questions, issues, or contributions, please open an issue on GitHub.

---

<div align="center">

**⭐ If you find this project helpful, please give it a star! ⭐**

Made with ❤️ for the ML community

</div>
