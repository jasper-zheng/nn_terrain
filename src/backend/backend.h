// Adapted from https://github.com/acids-ircam/nn_tilde/blob/master/src/backend/backend.h
//


#pragma once
#include <mutex>
#include <string>
#include <torch/script.h>
#include <torch/torch.h>
#include <vector>


// The sizes of a terrain's network. They are saved with it in a checkpoint.
struct terrain_shape {
    int in_dim{2}, out_dim{8}, c_max{128};
    float gauss_scale{0.1f};
    int mapping_size{256};
};

struct FourierCPPNImpl : torch::nn::Module {
    
    FourierCPPNImpl(const terrain_shape &shape) :
        shape(shape),
        fc_in_linear(torch::nn::Linear(shape.in_dim, shape.c_max)),
        fc_in_gau(torch::nn::Linear(shape.mapping_size*2, shape.c_max)),
        fc2(torch::nn::Linear(shape.c_max, shape.c_max)),
        fc3(torch::nn::Linear(shape.c_max, shape.c_max)),
        fc4(torch::nn::Linear(shape.c_max, shape.c_max)),
        fc_out(torch::nn::Linear(shape.c_max, shape.out_dim)),
        prelu1(torch::nn::PReLU()),
        prelu2(torch::nn::PReLU()),
        prelu3(torch::nn::PReLU()),
        prelu4(torch::nn::PReLU()),
        two_pi(torch::tensor(2 * M_PI)),
        B_T(torch::normal(0, shape.gauss_scale, {shape.mapping_size, shape.in_dim}).transpose(0, 1))
    {
        // Construct and register submodules.
        if (shape.gauss_scale == 0.0f) {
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
        if (shape.gauss_scale > 0.0f) {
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
    
    // A separate network with the same weights. It starts out tiny, because giving a large network its random
    // weights takes much longer than the copy.
    std::shared_ptr<FourierCPPNImpl> copy(torch::Device device) const {
        auto result = std::make_shared<FourierCPPNImpl>(terrain_shape{1, 1, 1, shape.gauss_scale, 1});
        result->shape = shape;
        auto take = [&](const std::vector<torch::Tensor> &to, const std::vector<torch::Tensor> &from) {
            for (size_t i(0); i < from.size(); i++) {
                to[i].set_data(from[i].detach().to(device, from[i].scalar_type(), /*non_blocking=*/false, /*copy=*/true));
            }
        };
        take(result->parameters(), parameters());
        take(result->buffers(), buffers());
        return result;
    }

    terrain_shape shape;
    torch::nn::Linear fc_in_linear{nullptr}, fc_in_gau{nullptr}, fc2{nullptr}, fc3{nullptr}, fc4{nullptr}, fc_out{nullptr};
    torch::nn::PReLU prelu1{nullptr}, prelu2{nullptr}, prelu3{nullptr}, prelu4{nullptr};
    torch::Tensor two_pi{nullptr}, B_T{nullptr};
};
TORCH_MODULE(FourierCPPN);

// Throws if it can't write the file.
void save_checkpoint(const FourierCPPNImpl &network, const std::string &path);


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
