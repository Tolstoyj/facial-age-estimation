#include <iostream>
#include <string>
#include <getopt.h>
#include "trainer.h"

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n"
              << "Options:\n"
              << "  -d, --data-root PATH       Path to processed data directory (required)\n"
              << "  -m, --model-save-dir PATH  Path to save models (default: ../models)\n"
              << "  -r, --results-dir PATH     Path to save results (default: ../results)\n"
              << "  -b, --batch-size SIZE      Batch size (default: 32)\n"
              << "  -e, --epochs NUM           Number of epochs (default: 30)\n"
              << "  -l, --learning-rate LR     Learning rate (default: 0.0001)\n"
              << "  -w, --weight-decay WD      Weight decay (default: 0.0001)\n"
              << "  -s, --image-size SIZE      Image size (default: 224)\n"
              << "  -h, --help                 Show this help message\n";
}

int main(int argc, char* argv[]) {
    TrainingConfig config;
    
    // Default values
    config.model_save_dir = "../models";
    config.results_dir = "../results";
    config.batch_size = 32;
    config.num_epochs = 30;
    config.learning_rate = 1e-4;
    config.weight_decay = 1e-4;
    config.image_size = 224;
    config.num_workers = 0;
    
    // Parse command line arguments
    static struct option long_options[] = {
        {"data-root", required_argument, 0, 'd'},
        {"model-save-dir", required_argument, 0, 'm'},
        {"results-dir", required_argument, 0, 'r'},
        {"batch-size", required_argument, 0, 'b'},
        {"epochs", required_argument, 0, 'e'},
        {"learning-rate", required_argument, 0, 'l'},
        {"weight-decay", required_argument, 0, 'w'},
        {"image-size", required_argument, 0, 's'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };
    
    int option_index = 0;
    int c;
    
    while ((c = getopt_long(argc, argv, "d:m:r:b:e:l:w:s:h", long_options, &option_index)) != -1) {
        switch (c) {
            case 'd':
                config.data_root = optarg;
                break;
            case 'm':
                config.model_save_dir = optarg;
                break;
            case 'r':
                config.results_dir = optarg;
                break;
            case 'b':
                config.batch_size = std::stoi(optarg);
                break;
            case 'e':
                config.num_epochs = std::stoi(optarg);
                break;
            case 'l':
                config.learning_rate = std::stod(optarg);
                break;
            case 'w':
                config.weight_decay = std::stod(optarg);
                break;
            case 's':
                config.image_size = std::stoi(optarg);
                break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }
    
    // Check required arguments
    if (config.data_root.empty()) {
        std::cerr << "Error: --data-root is required\n";
        print_usage(argv[0]);
        return 1;
    }
    
    // Detect device
    if (torch::cuda::is_available()) {
        config.use_cuda = true;
        std::cout << "✓ CUDA available\n";
    } else if (torch::mps::is_available()) {
        config.use_mps = true;
        std::cout << "✓ MPS (Metal) available\n";
    } else {
        std::cout << "⚠ Using CPU\n";
    }
    
    // Print configuration
    std::cout << "\nConfiguration:\n"
              << "  Data Root: " << config.data_root << "\n"
              << "  Model Save Dir: " << config.model_save_dir << "\n"
              << "  Results Dir: " << config.results_dir << "\n"
              << "  Batch Size: " << config.batch_size << "\n"
              << "  Epochs: " << config.num_epochs << "\n"
              << "  Learning Rate: " << config.learning_rate << "\n"
              << "  Image Size: " << config.image_size << "x" << config.image_size << "\n"
              << std::endl;
    
    // Create trainer and start training
    try {
        Trainer trainer(config);
        trainer.train();
        trainer.save_results();
        std::cout << "\n✓ Training complete!\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}

