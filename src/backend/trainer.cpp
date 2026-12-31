#include "trainer.h"

// How often playing and plotting get to see the progress of a cycle.
static constexpr std::chrono::milliseconds publish_interval{20};

class LatentDataset : public torch::data::datasets::Dataset<LatentDataset> {
private:
    torch::Tensor data, targets;

public:
    LatentDataset(torch::Tensor data, torch::Tensor targets)
        : data(data), targets(targets) {}

    torch::optional<size_t> size() const override {
        return data.size(0);
    }

    torch::data::Example<> get(size_t index) override {
        return {data[index], targets[index]};
    }
};

// MAIN THREAD

terrain_trainer::terrain_trainer(FourierCPPN network) : m_network(network.ptr()), m_given(network.ptr()) {
    at::init_num_threads();
    m_thread = std::thread([this] { run(); });
}

terrain_trainer::~terrain_trainer() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_one();
    m_thread.join();
}

void terrain_trainer::set_network(FourierCPPN network) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_given = network.ptr();
    m_network.publish(m_given);
}

void terrain_trainer::set_dataset(torch::Tensor coords, torch::Tensor latents) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_coords = coords;
    m_latents = latents;
}

void terrain_trainer::use_gpu(bool value) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_device = torch::kCPU;
    if (value && torch::hasCUDA()) {
        m_device = torch::kCUDA;
    } else if (value && torch::hasMPS()) {
        m_device = torch::kMPS;
    }
}

void terrain_trainer::train(const training_cycle &cycle) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_cycles.push_back(cycle);
    }
    m_wake.notify_one();
}

std::vector<training_result> terrain_trainer::take_results() {
    std::lock_guard<std::mutex> lock(m_mutex);
    return std::exchange(m_results, {});
}

// TRAINING THREAD

void terrain_trainer::run() {
    std::unique_lock<std::mutex> lock(m_mutex);
    while (true) {
        m_wake.wait(lock, [this] { return m_stop || !m_cycles.empty(); });
        if (m_stop) {
            return;
        }
        const training_cycle cycle = m_cycles.front();
        m_cycles.pop_front();

        lock.unlock();
        training_result result;
        try {
            result = run_cycle(cycle);
        } catch (const std::exception &e) {
            result.error = e.what();
        }
        lock.lock();
        m_results.push_back(result);
    }
}

training_result terrain_trainer::run_cycle(const training_cycle &cycle) {
    std::unique_lock<std::mutex> lock(m_mutex);
    auto dataset = LatentDataset(m_coords, m_latents).map(torch::data::transforms::Stack<>());
    lock.unlock();
    auto batches = torch::data::make_data_loader(std::move(dataset), torch::data::DataLoaderOptions().batch_size(cycle.batch_size));

    int batch_count = 0;
    float loss_sum = 0.0f;
    for (int epoch(0); epoch < cycle.epochs; epoch++) {
        for (auto &batch : *batches) {
            if (!catch_up(batch_count == 0)) {
                return {epoch, batch_count ? loss_sum / batch_count : 0.0f, ""};
            }
            m_optimizer->param_groups()[0].options().set_lr(cycle.learning_rate);
            m_optimizer->zero_grad();
            torch::Tensor prediction = m_trained->forward(batch.data.to(m_trained_on));
            torch::Tensor loss = torch::mse_loss(prediction, batch.target.to(m_trained_on));
            loss.backward();
            m_optimizer->step();

            loss_sum += loss.item<float>();
            batch_count++;
            if (std::chrono::steady_clock::now() - m_published_at >= publish_interval) {
                publish();
            }
        }
    }
    if (batch_count == 0) {
        throw std::runtime_error("no batches were found for training");
    }
    publish();
    return {cycle.epochs, loss_sum / batch_count, ""};
}

// Takes over what the main thread changed since the last batch. Returns false if the cycle has to end.
bool terrain_trainer::catch_up(bool first_batch) {
    std::unique_lock<std::mutex> lock(m_mutex);
    const auto given = m_given;
    const auto device = m_device;
    const bool stop = m_stop;
    lock.unlock();

    const bool replaced = given != m_trained_from;
    if (stop || (replaced && !first_batch)) {
        return false;
    }
    if (replaced || device != m_trained_on) {
        m_trained = (replaced ? given : m_trained)->copy(device);
        m_trained_from = given;
        m_trained_on = device;
        m_optimizer = std::make_unique<torch::optim::Adam>(m_trained->parameters());
    }
    return true;
}

void terrain_trainer::publish() {
    auto copy = m_trained->copy(torch::kCPU);
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_given == m_trained_from) { // otherwise set_network() has published a newer one
        m_network.publish(copy);
    }
    m_published_at = std::chrono::steady_clock::now();
}
