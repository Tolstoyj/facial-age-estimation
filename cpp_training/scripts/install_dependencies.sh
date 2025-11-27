#!/bin/bash

# Script to install dependencies for C++ training

set -e

echo "Installing dependencies for C++ training..."

# Check OS
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Detected macOS"
    
    # Install OpenCV via Homebrew
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Please install Homebrew first:"
        echo "  /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        exit 1
    fi
    
    echo "Installing OpenCV..."
    brew install opencv
    
    echo "✓ OpenCV installed"
    
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "Detected Linux"
    
    # Install OpenCV
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y libopencv-dev
    elif command -v yum &> /dev/null; then
        sudo yum install -y opencv-devel
    else
        echo "Please install OpenCV manually for your distribution"
        exit 1
    fi
    
    echo "✓ OpenCV installed"
else
    echo "Unsupported OS: $OSTYPE"
    exit 1
fi

echo ""
echo "✓ Dependencies installed!"
echo ""
echo "Next steps:"
echo "  1. Run ./scripts/setup_libtorch.sh to download LibTorch"
echo "  2. Run ./scripts/build.sh to build the project"

