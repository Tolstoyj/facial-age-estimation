#ifndef TRAINER_H
#define TRAINER_H

#include <torch/torch.h>
#include <string>
#include <vector>
#include "model.h"
#include "dataset.h"

struct TrainingConfig {
    std::string data_root;
    std::string model_save_dir;
    std::string results_dir;
    int batch_size = 32;
    int num_epochs = 30;
    double learning_rate = 1e-4;
    double weight_decay = 1e-4;
    int image_size = 224;
    int num_workers = 0;  // 0 for MPS compatibility
    bool use_mps = false;
    bool use_cuda = false;
};

struct TrainingMetrics {
    std::vector<double> train_loss;
    std::vector<double> train_mae;
    std::vector<double> train_rmse;
    std::vector<double> val_loss;
    std::vector<double> val_mae;
    std::vector<double> val_rmse;
    std::vector<double> epoch_times;
};

class Trainer {
public:
    Trainer(const TrainingConfig& config);
    
    void train();
    void save_results();
    
private:
    TrainingConfig config_;
    TrainingMetrics metrics_;
    AgeEstimationModel model_;
    torch::Device device_;
    
    std::tuple<double, double, double> validate_impl(
        const std::string& split_name,
        torch::nn::MSELoss& criterion);
    double calculate_mae(const std::vector<double>& predictions, const std::vector<double>& targets);
    double calculate_rmse(const std::vector<double>& predictions, const std::vector<double>& targets);
    torch::Device get_device();
};

#endif // TRAINER_H

