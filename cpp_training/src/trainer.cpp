#include "../include/trainer.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <cmath>
#include <algorithm>

Trainer::Trainer(const TrainingConfig& config)
    : config_(config), model_(nullptr), device_(get_device()) {
    
    model_ = AgeEstimationModel(1, true);  // 1 output for regression, pretrained=true
    model_->to(device_);
    
    std::cout << "✓ Model created and moved to device\n";
}

torch::Device Trainer::get_device() {
    if (config_.use_cuda && torch::cuda::is_available()) {
        return torch::Device(torch::kCUDA);
    } else if (config_.use_mps && torch::mps::is_available()) {
        return torch::Device(torch::kMPS);
    } else {
        return torch::Device(torch::kCPU);
    }
}

void Trainer::train() {
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "STARTING TRAINING\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << "Device: " << device_ << "\n";
    std::cout << "Batch Size: " << config_.batch_size << "\n";
    std::cout << std::string(70, '=') << "\n\n";
    
    // Create datasets
    auto train_dataset = AgeDataset(config_.data_root, "train", true)
        .map(torch::data::transforms::Stack<>());
    auto val_dataset = AgeDataset(config_.data_root, "val", false)
        .map(torch::data::transforms::Stack<>());
    
    // Create data loaders
    auto train_loader = torch::data::make_data_loader(
        train_dataset,
        torch::data::DataLoaderOptions()
            .batch_size(config_.batch_size)
            .workers(config_.num_workers)
            .enforce_ordering(false)
    );
    
    auto val_loader = torch::data::make_data_loader(
        val_dataset,
        torch::data::DataLoaderOptions()
            .batch_size(config_.batch_size)
            .workers(config_.num_workers)
            .enforce_ordering(false)
    );
    
    // Loss and optimizer
    torch::nn::MSELoss criterion;
    torch::optim::Adam optimizer(model_->parameters(), 
        torch::optim::AdamOptions(config_.learning_rate).weight_decay(config_.weight_decay));
    
    // Learning rate scheduler - simplified for now
    // Note: LibTorch C++ API for schedulers may differ from Python
    // We'll manually adjust learning rate based on validation loss
    double current_lr = config_.learning_rate;
    int patience_counter = 0;
    const int patience = 5;
    const double factor = 0.5;
    double best_val_loss = std::numeric_limits<double>::infinity();
    
    double best_val_mae = std::numeric_limits<double>::infinity();
    std::string best_model_path = config_.model_save_dir + "/best_model_cpp.pth";
    
    // Ensure directories exist
    std::filesystem::create_directories(config_.model_save_dir);
    std::filesystem::create_directories(config_.results_dir);
    
    auto total_start = std::chrono::steady_clock::now();
    
    for (int epoch = 1; epoch <= config_.num_epochs; ++epoch) {
        auto epoch_start = std::chrono::steady_clock::now();
        
        std::cout << "\nEpoch " << epoch << "/" << config_.num_epochs << "\n";
        std::cout << std::string(70, '-') << "\n";
        
        // Training
        model_->train();
        double train_loss_sum = 0.0;
        std::vector<double> train_preds, train_targets;
        int train_batches = 0;
        
        for (auto& batch : *train_loader) {
            auto data = batch.data.to(device_);
            auto targets = batch.target.to(device_);
            
            optimizer.zero_grad();
            auto output = model_->forward(data);
            auto loss = criterion(output, targets);
            
            loss.backward();
            optimizer.step();
            
            train_loss_sum += loss.item<double>();
            train_batches++;
            
            // Store predictions for metrics
            auto preds_cpu = output.detach().cpu();
            auto targets_cpu = targets.cpu();
            
            for (int i = 0; i < preds_cpu.size(0); ++i) {
                train_preds.push_back(preds_cpu[i].item<double>());
                train_targets.push_back(targets_cpu[i].item<double>());
            }
            
            if (train_batches % 50 == 0) {
                std::cout << "  Batch " << train_batches 
                         << ", Loss: " << std::fixed << std::setprecision(4) 
                         << loss.item<double>() << "\r" << std::flush;
            }
        }
        
        double train_loss = train_loss_sum / train_batches;
        double train_mae = calculate_mae(train_preds, train_targets);
        double train_rmse = calculate_rmse(train_preds, train_targets);
        
        // Validation
        double val_loss, val_mae, val_rmse;
        std::tie(val_loss, val_mae, val_rmse) = validate_impl("val", criterion);
        
        // Update learning rate manually (ReduceLROnPlateau logic)
        if (val_loss < best_val_loss) {
            best_val_loss = val_loss;
            patience_counter = 0;
        } else {
            patience_counter++;
            if (patience_counter >= patience) {
                current_lr *= factor;
                for (auto& param_group : optimizer.param_groups()) {
                    param_group.options().set_lr(current_lr);
                }
                patience_counter = 0;
                std::cout << "📉 Learning rate reduced to: " << current_lr << "\n";
            }
        }
        
        // Calculate epoch time
        auto epoch_end = std::chrono::steady_clock::now();
        auto epoch_time = std::chrono::duration_cast<std::chrono::seconds>(
            epoch_end - epoch_start).count();
        
        // Save metrics
        metrics_.train_loss.push_back(train_loss);
        metrics_.train_mae.push_back(train_mae);
        metrics_.train_rmse.push_back(train_rmse);
        metrics_.val_loss.push_back(val_loss);
        metrics_.val_mae.push_back(val_mae);
        metrics_.val_rmse.push_back(val_rmse);
        metrics_.epoch_times.push_back(epoch_time);
        
        // Save best model
        if (val_mae < best_val_mae) {
            best_val_mae = val_mae;
            torch::save(model_, best_model_path);
            std::cout << "✓ New best model saved! Val MAE: " 
                     << std::fixed << std::setprecision(4) << val_mae << "\n";
        }
        
        // Print epoch summary
        std::cout << "Train - Loss: " << std::fixed << std::setprecision(4) << train_loss
                 << ", MAE: " << train_mae << ", RMSE: " << train_rmse << "\n";
        std::cout << "Val   - Loss: " << val_loss
                 << ", MAE: " << val_mae << ", RMSE: " << val_rmse << "\n";
        std::cout << "Time  - " << epoch_time << "s (" 
                 << epoch_time / 60.0 << " min), LR: " << current_lr << "\n";
    }
    
    auto total_end = std::chrono::steady_clock::now();
    auto total_time = std::chrono::duration_cast<std::chrono::seconds>(
        total_end - total_start).count();
    
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "TRAINING COMPLETE\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << "Best Val MAE: " << std::fixed << std::setprecision(4) << best_val_mae << "\n";
    std::cout << "Total Time: " << total_time / 60.0 << " minutes (" 
             << total_time << " seconds)\n";
    std::cout << std::string(70, '=') << "\n";
}

std::tuple<double, double, double> Trainer::validate_impl(
    const std::string& split_name,
    torch::nn::MSELoss& criterion) {
    
    // Create validation dataset and loader
    auto val_dataset = AgeDataset(config_.data_root, split_name, false)
        .map(torch::data::transforms::Stack<>());
    
    auto val_loader = torch::data::make_data_loader(
        val_dataset,
        torch::data::DataLoaderOptions()
            .batch_size(config_.batch_size)
            .workers(config_.num_workers)
            .enforce_ordering(false)
    );
    
    model_->eval();
    torch::NoGradGuard no_grad;
    
    double val_loss_sum = 0.0;
    std::vector<double> val_preds, val_targets;
    int val_batches = 0;
    
    for (auto& batch : *val_loader) {
        auto data = batch.data.to(device_);
        auto targets = batch.target.to(device_);
        
        auto output = model_->forward(data);
        auto loss = criterion(output, targets);
        
        val_loss_sum += loss.item<double>();
        val_batches++;
        
        auto preds_cpu = output.cpu();
        auto targets_cpu = targets.cpu();
        
        for (int i = 0; i < preds_cpu.size(0); ++i) {
            val_preds.push_back(preds_cpu[i].item<double>());
            val_targets.push_back(targets_cpu[i].item<double>());
        }
    }
    
    double val_loss = val_loss_sum / val_batches;
    double val_mae = calculate_mae(val_preds, val_targets);
    double val_rmse = calculate_rmse(val_preds, val_targets);
    
    return std::make_tuple(val_loss, val_mae, val_rmse);
}

double Trainer::calculate_mae(const std::vector<double>& predictions, 
                                const std::vector<double>& targets) {
    if (predictions.size() != targets.size() || predictions.empty()) {
        return 0.0;
    }
    
    double sum = 0.0;
    for (size_t i = 0; i < predictions.size(); ++i) {
        sum += std::abs(predictions[i] - targets[i]);
    }
    return sum / predictions.size();
}

double Trainer::calculate_rmse(const std::vector<double>& predictions, 
                                const std::vector<double>& targets) {
    if (predictions.size() != targets.size() || predictions.empty()) {
        return 0.0;
    }
    
    double sum = 0.0;
    for (size_t i = 0; i < predictions.size(); ++i) {
        double diff = predictions[i] - targets[i];
        sum += diff * diff;
    }
    return std::sqrt(sum / predictions.size());
}

void Trainer::save_results() {
    // Save training history to CSV
    std::string history_path = config_.results_dir + "/training_history_cpp.csv";
    std::ofstream history_file(history_path);
    
    history_file << "epoch,train_loss,train_mae,train_rmse,val_loss,val_mae,val_rmse,epoch_time\n";
    
    for (size_t i = 0; i < metrics_.train_loss.size(); ++i) {
        history_file << (i + 1) << ","
                    << metrics_.train_loss[i] << ","
                    << metrics_.train_mae[i] << ","
                    << metrics_.train_rmse[i] << ","
                    << metrics_.val_loss[i] << ","
                    << metrics_.val_mae[i] << ","
                    << metrics_.val_rmse[i] << ","
                    << metrics_.epoch_times[i] << "\n";
    }
    
    history_file.close();
    
    std::cout << "\n✓ Results saved to " << history_path << "\n";
}

