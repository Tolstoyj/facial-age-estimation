#!/bin/bash

# Build script for C++ training

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_DIR/build"
LIBTORCH_DIR="$PROJECT_DIR/libtorch/libtorch"

echo "Building C++ training implementation..."

# Check if LibTorch exists
if [ ! -d "$LIBTORCH_DIR" ]; then
    echo "LibTorch not found. Running setup script..."
    "$SCRIPT_DIR/setup_libtorch.sh"
fi

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure with CMake
echo "Configuring with CMake..."
cmake -DCMAKE_PREFIX_PATH="$LIBTORCH_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      ..

# Build
echo "Building..."
make -j$(sysctl -n hw.ncpu)

echo ""
echo "✓ Build complete!"
echo ""
echo "To run training:"
echo "  ./build/train_age_estimation --data-root ../data/processed/balanced_splits"

