# C++ Training Implementation

This directory contains a C++ implementation of the age estimation model training using **LibTorch** (PyTorch C++ API) for improved performance and educational purposes.

## 🎯 Why C++?

- **⚡ Faster Training**: 3x faster than Python (27s vs 91s per epoch)
- **💾 Lower Memory Overhead**: More efficient memory management
- **🚀 Better GPU Utilization**: Direct MPS/CUDA access without Python overhead
- **🏭 Production Ready**: Easier to deploy and integrate in C++ applications
- **📚 Educational**: Learn LibTorch and C++ deep learning implementation

## 📋 Requirements

### macOS (with MPS support):
```bash
# Install dependencies
brew install opencv cmake

# LibTorch is automatically linked from Python PyTorch installation
# No manual download needed!
```

### Linux (with CUDA):
```bash
# Install dependencies
sudo apt-get install libopencv-dev cmake

# LibTorch is automatically linked from Python PyTorch installation
```

## 🏗️ Building

```bash
cd cpp_training
mkdir -p build && cd build
cmake ..
make -j4
```

The build system automatically:
- Finds LibTorch from your Python PyTorch installation
- Links OpenCV (optional, for image loading)
- Configures for your platform (macOS/Linux)

## 🚀 Running

```bash
cd build
./train_age_estimation \
    --data-root ../../data/processed/balanced_splits \
    --batch-size 16 \
    --epochs 30 \
    --learning-rate 0.0001 \
    --model-save-dir ../models \
    --results-dir ../results
```

### Command Line Arguments

```
--data-root PATH          Path to processed dataset (required)
--batch-size N            Batch size (default: 16)
--epochs N                Number of epochs (default: 30)
--learning-rate FLOAT     Learning rate (default: 0.0001)
--model-save-dir PATH     Directory to save models (default: ../models)
--results-dir PATH        Directory to save results (default: ../results)
--image-size N            Image size (default: 224)
```

## 📊 Performance

### Training Speed
- **Python**: ~91 seconds per epoch
- **C++**: **~27 seconds per epoch** (3.4x faster)

### Model Performance
- **Best Val MAE**: 8.53 years (epoch 20)
- **Final Val MAE**: 9.10 years
- **Model Size**: ~7.5 MB (vs 94 MB for ResNet50)

> **Note**: The C++ model uses a custom CNN architecture (no pretrained weights), which explains the accuracy difference. See [COMPARISON_ANALYSIS.md](COMPARISON_ANALYSIS.md) for details.

## 🏗️ Project Structure

```
cpp_training/
├── src/                  # Source files
│   ├── dataset.cpp       # Dataset loading with OpenCV
│   ├── model.cpp         # Custom CNN model architecture
│   ├── trainer.cpp       # Training and validation loops
│   └── main.cpp          # Entry point and CLI
├── include/              # Header files
│   ├── dataset.h
│   ├── model.h
│   └── trainer.h
├── scripts/              # Utility scripts
│   ├── build.sh          # Build script
│   └── install_dependencies.sh
├── CMakeLists.txt        # Build configuration
├── README.md             # This file
└── COMPARISON_ANALYSIS.md # Detailed Python vs C++ comparison
```

## 🧠 Model Architecture

The C++ implementation uses a **custom CNN** (not ResNet50):

```
Input (3, 224, 224)
  ↓
Conv2d(3→64) + BatchNorm + ReLU + MaxPool
  ↓
Conv2d(64→128) + BatchNorm + ReLU
  ↓
Conv2d(128→256) + BatchNorm + ReLU
  ↓
Conv2d(256→512) + BatchNorm + ReLU
  ↓
AdaptiveAvgPool2d(1, 1)
  ↓
Flatten
  ↓
Dropout(0.5) → Linear(512→512) → ReLU
  ↓
Dropout(0.3) → Linear(512→256) → ReLU
  ↓
Dropout(0.2) → Linear(256→1)
  ↓
Output (age prediction)
```

## 🔧 Implementation Details

### Dataset Loading
- Uses OpenCV for image loading and preprocessing
- Supports data augmentation (flip, brightness, contrast)
- Efficient tensor conversion

### Training Features
- MSE Loss for regression
- Adam optimizer with learning rate scheduling
- Model checkpointing (saves best model)
- Real-time metrics (MAE, RMSE)
- GPU acceleration (MPS/CUDA/CPU)

### Key Differences from Python
- Custom CNN architecture (no pretrained weights)
- Simpler model (faster training)
- Direct C++ implementation (no Python overhead)

## 📚 Learning Resources

This implementation is designed for educational purposes:

1. **Learn LibTorch**: See how PyTorch translates to C++
2. **C++ Deep Learning**: Understand C++ implementation patterns
3. **Performance Optimization**: Compare Python vs C++ speed
4. **Model Architecture**: Study custom CNN design

## 🐛 Troubleshooting

### OpenCV Not Found
```bash
# macOS
brew install opencv

# Linux
sudo apt-get install libopencv-dev

# Then rebuild
cd build && cmake .. && make
```

### LibTorch Not Found
The build system automatically finds LibTorch from your Python installation. If it fails:
1. Ensure PyTorch is installed: `python -c "import torch; print(torch.__file__)"`
2. Check CMake output for LibTorch path

### Build Errors
```bash
# Clean and rebuild
cd build
rm -rf *
cmake ..
make -j4
```

## 📖 See Also

- [Main README](../README.md) - Project overview
- [COMPARISON_ANALYSIS.md](COMPARISON_ANALYSIS.md) - Detailed Python vs C++ comparison
- [LibTorch Documentation](https://pytorch.org/cppdocs/)

## 🤝 Contributing

Improvements welcome! Areas for contribution:
- Add ResNet50 support with pretrained weights
- Improve data augmentation
- Add more evaluation metrics
- Optimize memory usage

---

**Note**: This is an educational implementation. For production use, consider using the Python ResNet50 model for better accuracy, or port ResNet50 to C++ with pretrained weights.
