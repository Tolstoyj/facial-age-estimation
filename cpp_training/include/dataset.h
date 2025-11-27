#ifndef DATASET_H
#define DATASET_H

#include <torch/torch.h>
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;

class AgeDataset : public torch::data::datasets::Dataset<AgeDataset> {
public:
    AgeDataset(const std::string& data_root, const std::string& split, bool train = true);
    
    torch::data::Example<> get(size_t index) override;
    
    torch::optional<size_t> size() const override;

private:
    std::vector<std::string> image_paths_;
    std::vector<float> ages_;
    bool train_;
    torch::data::transforms::Normalize<> normalize_;
    
    void load_images(const std::string& data_root, const std::string& split);
    torch::Tensor load_image(const std::string& path);
    torch::Tensor augment_image(const torch::Tensor& image);
};

#endif // DATASET_H
