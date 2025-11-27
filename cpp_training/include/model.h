#ifndef MODEL_H
#define MODEL_H

#include <torch/torch.h>

struct AgeEstimationModelImpl : torch::nn::Module {
    AgeEstimationModelImpl(int num_classes = 1, bool pretrained = true);
    
    torch::Tensor forward(torch::Tensor x);
    
private:
    torch::nn::Sequential backbone_;
    torch::nn::Sequential classifier_;
};

TORCH_MODULE(AgeEstimationModel);

#endif // MODEL_H

