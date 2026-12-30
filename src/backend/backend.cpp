// Adapted from https://github.com/acids-ircam/nn_tilde/blob/master/src/backend/backend.cpp

#include "backend.h"
#include <algorithm>
#include <filesystem>
#include <iostream>

#define CPU torch::kCPU
#define CUDA torch::kCUDA
#define MPS torch::kMPS

FCPPN::FCPPN() : m_loaded(0), m_device(CPU) {
    at::init_num_threads();
  }

Backend::Backend() : m_loaded(0), m_device(CPU) {
  at::init_num_threads();
}

int Backend::load(std::string path) {
  try {
    auto model = torch::jit::load(path);
    model.eval();
    model.to(m_device);

    std::unique_lock<std::mutex> model_lock(m_model_mutex);
    m_model = model;
    m_loaded = 1;
    model_lock.unlock();

    m_available_methods = get_available_methods();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

std::vector<std::string> Backend::get_available_methods() {
  std::vector<std::string> methods;
  try {
    std::vector<c10::IValue> dumb_input = {};

    std::unique_lock<std::mutex> model_lock(m_model_mutex);
    auto methods_from_model =
        m_model.get_method("get_methods")(dumb_input).toList();
    model_lock.unlock();

    for (int i = 0; i < methods_from_model.size(); i++) {
      methods.push_back(methods_from_model.get(i).toStringRef());
    }
  } catch (...) {
    std::unique_lock<std::mutex> model_lock(m_model_mutex);
    for (const auto &m : m_model.get_methods()) {
      try {
        auto method_params = m_model.attr(m.name() + "_params");
        methods.push_back(m.name());
      } catch (...) {
      }
    }
    model_lock.unlock();
  }
  return methods;
}

std::vector<int> Backend::get_method_params(std::string method) {
  std::vector<int> params;

  if (std::find(m_available_methods.begin(), m_available_methods.end(),
                method) != m_available_methods.end()) {
    try {
      std::unique_lock<std::mutex> model_lock(m_model_mutex);
      auto p = m_model.attr(method + "_params").toTensor();
      model_lock.unlock();
      for (int i(0); i < 4; i++)
        params.push_back(p[i].item().to<int>());
    } catch (...) {
    }
  }
  return params;
}

bool Backend::is_loaded() { return m_loaded; }

void Backend::use_gpu(bool value) {
  std::unique_lock<std::mutex> model_lock(m_model_mutex);
  if (value) {
    if (torch::hasCUDA()) {
      std::cout << "sending model to cuda" << std::endl;
      m_device = CUDA;
    } else if (torch::hasMPS()) {
      std::cout << "sending model to mps" << std::endl;
      m_device = MPS;
    } else {
      std::cout << "sending model to cpu" << std::endl;
      m_device = CPU;
    }
  } else {
    m_device = CPU;
  }
  m_model.to(m_device);
}

void FCPPN::use_gpu(bool value) {
    std::unique_lock<std::mutex> model_lock(m_model_mutex);
    if (value) {
        if (torch::hasCUDA()) {
          std::cout << "sending model to cuda" << std::endl;
          m_device = CUDA;
        } else if (torch::hasMPS()) {
          std::cout << "sending model to mps" << std::endl;
          m_device = MPS;
        } else {
          std::cout << "sending model to cpu" << std::endl;
          m_device = CPU;
        }
    } else {
        m_device = CPU;
    }
    m_model->to(m_device);
    sample_tensor = sample_tensor.to(m_device);
    model_lock.unlock();
}

bool FCPPN::save(std::string save_path, std::string save_name, int m_in_dim, int m_out_dim,
                    int m_cmax, float m_gauss_scale, int m_mapping_size) {
    try {
        m_model->to(CPU);
        // TODO: this is not a save path:
        torch::serialize::OutputArchive archive;
        m_model->save(archive);
        
        archive.write("m_in_dim", torch::tensor(m_in_dim));
        archive.write("m_out_dim", torch::tensor(m_out_dim));
        archive.write("m_cmax", torch::tensor(m_cmax));
        archive.write("m_gauss_scale", torch::tensor(m_gauss_scale));
        archive.write("m_mapping_size", torch::tensor(m_mapping_size));

        // Save the archive to the specified file path
        std::string src_path_str = (std::filesystem::path(save_path) / save_name).string();
        archive.save_to(src_path_str);
        
        m_model->to(m_device);
        return true;
    } catch (const std::exception &e) {
        m_model->to(m_device);
        throw e;
        return false;
    }
}

void FCPPN::init_optimizer(float lr) {
    optimizer.reset();
    optimizer = std::make_unique<torch::optim::Adam>(m_model->parameters(), lr);
    optimizer_init = true;
}

float FCPPN::train_for(int epoch){
    size_t batch_count = 0;
    float loss_log = 0.0;
    for (int i(0); i < epoch; i++){
        for (auto& batch : *data_loader) {
            // Lock per batch (not per cycle) so the audio thread's try_lock in
            // cppn_infer keeps succeeding and the live latent updates during
            // training. PReLU/Linear-only net => train()/eval() forward are
            // identical, so an interleaved audio read between batches is safe.
            torch::Tensor loss;
            {
                std::unique_lock<std::mutex> model_lock(m_model_mutex);
                m_model->train();
                optimizer->zero_grad();
                torch::Tensor batch_data = batch.data.to(m_device);
                torch::Tensor prediction = m_model->forward(batch_data);

                torch::Tensor batch_target = batch.target.to(m_device);

                loss = torch::mse_loss(prediction, batch_target);
                loss.backward();

                optimizer->step();
                m_model->eval();
            }
            // sync the scalar loss outside the lock to avoid stalling inference
            loss_log += loss.to(torch::kCPU).item<float>();
            batch_count++;
        }
    }
    if (batch_count == 0){
        throw std::runtime_error("no batches were found for training");
    }
    loss_log /= batch_count;
    return loss_log;
}
