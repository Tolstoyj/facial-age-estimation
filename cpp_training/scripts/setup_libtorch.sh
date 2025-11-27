#!/bin/bash

# Script to download and setup LibTorch for macOS

set -e

echo "Setting up LibTorch for macOS..."

# Detect architecture
ARCH=$(uname -m)
if [ "$ARCH" == "arm64" ]; then
    echo "Detected Apple Silicon (ARM64)"
    # Try latest stable version - using 2.0.1 which is more stable
    LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.0.1.zip"
elif [ "$ARCH" == "x86_64" ]; then
    echo "Detected Intel (x86_64)"
    LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-x86_64-2.0.1.zip"
else
    echo "Unknown architecture: $ARCH"
    exit 1
fi

# Download LibTorch
echo "Downloading LibTorch (this may take a few minutes)..."
cd "$(dirname "$0")/.."
mkdir -p libtorch
cd libtorch

if [ ! -f "libtorch.zip" ]; then
    echo "Downloading from: $LIBTORCH_URL"
    curl -L --progress-bar -o libtorch.zip "$LIBTORCH_URL" || {
        echo "Download failed. Trying alternative method..."
        echo "Please download LibTorch manually from:"
        echo "https://pytorch.org/get-started/locally/"
        echo "Extract to: $(pwd)/libtorch/"
        exit 1
    }
fi

# Verify download
if [ ! -s "libtorch.zip" ]; then
    echo "Error: Downloaded file is empty or corrupted"
    rm -f libtorch.zip
    exit 1
fi

# Extract
if [ ! -d "libtorch" ]; then
    echo "Extracting LibTorch (this may take a minute)..."
    unzip -q libtorch.zip || {
        echo "Extraction failed. File may be corrupted."
        echo "Try deleting libtorch.zip and running again."
        exit 1
    }
fi

echo "✓ LibTorch setup complete!"
echo ""
echo "To build the project:"
echo "  cd build"
echo "  cmake -DCMAKE_PREFIX_PATH=../libtorch/libtorch .."
echo "  make -j4"

