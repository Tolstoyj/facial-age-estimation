#include "../include/dataset.h"
#ifdef NO_OPENCV
// Stub implementation without OpenCV - will use LibTorch's image loading
#include <iostream>
#else
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#endif
#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <algorithm>
#include <cctype>

namespace fs = std::filesystem;

AgeDataset::AgeDataset(const std::string& data_root, const std::string& split, bool train)
    : train_(train),
      normalize_(torch::data::transforms::Normalize<>(
          {0.485, 0.456, 0.406}, {0.229, 0.224, 0.225})) {
    
    load_images(data_root, split);
}

// load_images is now defined with parameters in the header

void AgeDataset::load_images(const std::string& data_root, const std::string& split) {
    fs::path split_dir = fs::path(data_root) / split;
    
    if (!fs::exists(split_dir)) {
        throw std::runtime_error("Split directory does not exist: " + split_dir.string());
    }
    
    // Iterate through age directories (001, 002, etc.)
    for (const auto& entry : fs::directory_iterator(split_dir)) {
        if (!entry.is_directory()) continue;
        
        std::string dir_name = entry.path().filename().string();
        
        // Try to parse age from directory name
        try {
            int age = std::stoi(dir_name);
            
            // Load all PNG images in this age directory
            for (const auto& img_entry : fs::directory_iterator(entry.path())) {
                if (img_entry.is_regular_file()) {
                    std::string ext = img_entry.path().extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                    
                    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
                        image_paths_.push_back(img_entry.path().string());
                        ages_.push_back(static_cast<float>(age));
                    }
                }
            }
        } catch (const std::exception&) {
            // Skip directories that don't represent ages
            continue;
        }
    }
    
    std::cout << "  Loaded " << image_paths_.size() << " samples from " << split << " split\n";
}

torch::data::Example<> AgeDataset::get(size_t index) {
    if (index >= image_paths_.size()) {
        throw std::out_of_range("Index out of range");
    }
    
    torch::Tensor image = load_image(image_paths_[index]);
    
    if (train_) {
        image = augment_image(image);
    }
    
    // Normalize
    image = normalize_(image);
    
    torch::Tensor age = torch::tensor(ages_[index], torch::kFloat32);
    
    return {image, age};
}

torch::optional<size_t> AgeDataset::size() const {
    return image_paths_.size();
}

torch::Tensor AgeDataset::load_image(const std::string& path) {
#ifdef NO_OPENCV
    // Simple implementation using basic file I/O
    // Note: This is a placeholder - for production, use OpenCV or LibTorch's image decoder
    // For now, we'll create a dummy tensor
    std::cerr << "Warning: OpenCV not available. Using placeholder image loading." << std::endl;
    std::cerr << "Please install OpenCV: brew install opencv" << std::endl;
    
    // Return a dummy tensor (will need proper implementation)
    return torch::zeros({3, 224, 224}, torch::kFloat32);
#else
    // Load image using OpenCV
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + path);
    }
    
    // Convert BGR to RGB
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    
    // Resize to 224x224
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(224, 224));
    
    // Convert to tensor: HWC -> CHW, and normalize to [0, 1]
    torch::Tensor tensor = torch::from_blob(
        resized.data,
        {resized.rows, resized.cols, 3},
        torch::kByte
    ).clone();
    
    tensor = tensor.permute({2, 0, 1}).to(torch::kFloat32).div(255.0);
    
    return tensor;
#endif
}

torch::Tensor AgeDataset::augment_image(const torch::Tensor& image) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<> dis(0.0, 1.0);
    
    torch::Tensor aug = image.clone();
    
    // Random horizontal flip (50% chance)
    if (dis(gen) < 0.5) {
        aug = torch::flip(aug, {2});  // Flip width dimension
    }
    
    // Random rotation (-15 to +15 degrees)
    if (dis(gen) < 0.5) {
        double angle = (dis(gen) - 0.5) * 30.0;  // -15 to +15
        // Note: LibTorch doesn't have built-in rotation, so we'll skip for now
        // or implement using affine transforms if needed
    }
    
    // Color jitter (brightness and contrast)
    if (dis(gen) < 0.5) {
        double brightness = 0.85 + dis(gen) * 0.3;  // 0.85 to 1.15
        aug = aug * brightness;
        aug = torch::clamp(aug, 0.0, 1.0);
    }
    
    if (dis(gen) < 0.5) {
        double contrast = 0.85 + dis(gen) * 0.3;  // 0.85 to 1.15
        aug = (aug - 0.5) * contrast + 0.5;
        aug = torch::clamp(aug, 0.0, 1.0);
    }
    
    return aug;
}

