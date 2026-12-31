// Adapted from https://github.com/acids-ircam/nn_tilde/blob/master/src/backend/backend.cpp

#include "backend.h"
#include <algorithm>
#include <filesystem>
#include <iostream>

#define CPU torch::kCPU
#define CUDA torch::kCUDA
#define MPS torch::kMPS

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

void save_checkpoint(const FourierCPPNImpl &network, const std::string &path) {
    torch::serialize::OutputArchive archive;
    network.save(archive);

    archive.write("m_in_dim", torch::tensor(network.shape.in_dim));
    archive.write("m_out_dim", torch::tensor(network.shape.out_dim));
    archive.write("m_cmax", torch::tensor(network.shape.c_max));
    archive.write("m_gauss_scale", torch::tensor(network.shape.gauss_scale));
    archive.write("m_mapping_size", torch::tensor(network.shape.mapping_size));

    archive.save_to(path);
}
