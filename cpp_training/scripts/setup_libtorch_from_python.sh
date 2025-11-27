#!/bin/bash

# Alternative: Use LibTorch from existing Python PyTorch installation

set -e

echo "Setting up LibTorch from Python PyTorch installation..."

# Try to find PyTorch installation
PYTHON_PATH=$(python3 -c "import torch; import os; print(os.path.dirname(torch.__file__))" 2>/dev/null || echo "")

if [ -z "$PYTHON_PATH" ]; then
    echo "PyTorch not found in Python. Please install it first:"
    echo "  pip3 install torch torchvision"
    exit 1
fi

echo "Found PyTorch at: $PYTHON_PATH"

# Check if LibTorch is available
LIBTORCH_PATH="$PYTHON_PATH/lib"
if [ ! -d "$LIBTORCH_PATH" ]; then
    echo "LibTorch libraries not found at expected location"
    echo "Trying alternative locations..."
    
    # Try conda if available
    if command -v conda &> /dev/null; then
        CONDA_ENV=$(conda info --envs | grep '*' | awk '{print $1}')
        if [ ! -z "$CONDA_ENV" ]; then
            echo "Found conda environment: $CONDA_ENV"
            # LibTorch might be in conda env
        fi
    fi
    
    echo ""
    echo "LibTorch C++ libraries are separate from Python PyTorch."
    echo "Please download manually from: https://pytorch.org/get-started/locally/"
    exit 1
fi

# Create symlink or copy
cd "$(dirname "$0")/.."
mkdir -p libtorch

echo "Creating symlink to PyTorch LibTorch..."
# Note: Python PyTorch may not include full LibTorch, so this might not work
# But we can try

echo "⚠️  Note: Python PyTorch installation may not include full LibTorch C++ API"
echo "You may still need to download LibTorch separately"
echo ""
echo "For now, let's try to proceed with manual download instructions..."

