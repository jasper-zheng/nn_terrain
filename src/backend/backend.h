// Adapted from https://github.com/acids-ircam/nn_tilde/blob/master/src/backend/backend.h
//


#pragma once
#include <mutex>
#include <string>
#include <torch/script.h>
#include <torch/torch.h>
#include <vector>


class LatentDataset : public torch::data::datasets::Dataset<LatentDataset> {
private:
    torch::Tensor data, targets;
    
public:
    // Constructor
    LatentDataset(torch::Tensor data, torch::Tensor targets)
        : data(data), targets(targets) {}
    
    // Get size of dataset
    torch::optional<size_t> size() const override {
        return data.size(0);
    }

    // Get a single data sample
    torch::data::Example<> get(size_t index) override {
        return {data[index], targets[index]};
    }
};

struct FourierCPPNImpl : torch::nn::Module {
    
    FourierCPPNImpl(int in_dim, int out_dim, int c_max, float gauss_scale, int mapping_size) :
        fc_in_linear(torch::nn::Linear(in_dim, c_max)),
        fc_in_gau(torch::nn::Linear(mapping_size*2, c_max)),
        fc2(torch::nn::Linear(c_max, c_max)),
        fc3(torch::nn::Linear(c_max, c_max)),
        fc4(torch::nn::Linear(c_max, c_max)),
        fc_out(torch::nn::Linear(c_max, out_dim)),
        prelu1(torch::nn::PReLU()),
        prelu2(torch::nn::PReLU()),
        prelu3(torch::nn::PReLU()),
        prelu4(torch::nn::PReLU()),
        two_pi(torch::tensor(2 * M_PI)),
        B_T(torch::normal(0, gauss_scale, {mapping_size, in_dim}).transpose(0, 1))
    {
        // Construct and register submodules.
        gauss = gauss_scale;
        
        if (gauss == 0.0f) {
            register_module("fc_in_linear", fc_in_linear);
        } else {
            register_module("fc_in_gau", fc_in_gau);
            register_buffer("two_pi", two_pi);
            register_buffer("B_T", B_T);
        }
        register_module("prelu1", prelu1);
        register_module("fc2", fc2);
        register_module("prelu2", prelu2);
        register_module("fc3", fc3);
        register_module("prelu3", prelu3);
        register_module("fc4", fc4);
        register_module("prelu4", prelu4);
        register_module("fc_out", fc_out);
    }

    torch::Tensor forward(torch::Tensor x) {
        if (gauss > 0.0f) {
            x = torch::matmul(two_pi * x, B_T);
            x = torch::cat({x.sin(), x.cos()}, 1);
            x = prelu1(fc_in_gau(x));
        } else {
            x = prelu1(fc_in_linear(x));
        }
        x = prelu2(fc2(x));
        x = prelu3(fc3(x));
        x = prelu4(fc4(x));
        x = fc_out(x);
        
        return x;
    }
    
    float gauss;
    torch::nn::Linear fc_in_linear{nullptr}, fc_in_gau{nullptr}, fc2{nullptr}, fc3{nullptr}, fc4{nullptr}, fc_out{nullptr};
    torch::nn::PReLU prelu1{nullptr}, prelu2{nullptr}, prelu3{nullptr}, prelu4{nullptr};
    torch::Tensor two_pi{nullptr}, B_T{nullptr};
};
TORCH_MODULE(FourierCPPN);



class Backend {
public:
  torch::jit::script::Module m_model;
  int m_loaded;
  std::mutex m_model_mutex;
  std::vector<std::string> m_available_methods;
  c10::DeviceType m_device;
    
  Backend();
  std::vector<std::string> get_available_methods();
  std::vector<int> get_method_params(std::string method);
  int load(std::string path);
  bool is_loaded();
  void use_gpu(bool value);
};

// The sizes of a terrain's network. They are saved with it in a checkpoint.
struct terrain_shape {
    int in_dim, out_dim, c_max;
    float gauss_scale;
    int mapping_size;
};

// A terrain's network, and what it takes to train it. Lives as long as the Max object, which can swap in
// another network at any time. The audio, training, plotting and main threads all use it, and
// m_model_mutex guards everything in it.
class FCPPN {
public:
    FourierCPPN m_model{nullptr};
    std::mutex m_model_mutex;
    c10::DeviceType m_device;

    FCPPN();

    void set_model(FourierCPPN model);
    void set_dataset(torch::Tensor coords, torch::Tensor latents);
    void use_gpu(bool value);
    void save(const std::string &path, const terrain_shape &shape);
    float train_for(int epochs, int batch_size, double lr);

private:
    std::unique_ptr<torch::optim::Adam> m_optimizer;
    torch::Tensor m_coords, m_latents; // {points, dimensions}

    void reset_optimizer();
};





