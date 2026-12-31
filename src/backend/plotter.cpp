#include "plotter.h"

terrain_plotter::terrain_plotter() {
    m_thread = std::thread([this] { run(); });
}

terrain_plotter::~terrain_plotter() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_one();
    m_thread.join();
}

void terrain_plotter::request(plot_request request) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_request = std::move(request);
    }
    m_wake.notify_one();
}

std::optional<plot_result> terrain_plotter::take_result() {
    std::lock_guard<std::mutex> lock(m_mutex);
    return std::exchange(m_result, std::nullopt);
}

void terrain_plotter::run() {
    std::unique_lock<std::mutex> lock(m_mutex);
    while (true) {
        m_wake.wait(lock, [this] { return m_stop || m_request; });
        if (m_stop) {
            return;
        }
        const plot_request request = *std::exchange(m_request, std::nullopt);

        lock.unlock();
        plot_result result;
        try {
            result.values = plot(request);
        } catch (const std::exception &e) {
            result.error = e.what();
        }
        lock.lock();
        m_result = result;
    }
}

torch::Tensor terrain_plotter::plot(const plot_request &request) {
    c10::InferenceMode guard; // no autograd
    std::vector<torch::Tensor> rows;
    for (int64_t i(0); i < request.points.size(0) && !m_stop; i++) {
        torch::Tensor latents = request.network->forward(request.points[i]); // {columns, latent channels}
        rows.push_back(latents.narrow(1, request.first_channel, request.channel_count).t());
    }
    return torch::stack(rows).contiguous();
}
