#pragma once

#include "backend.h"
#include "published.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// What one "train" message asks for.
struct training_cycle {
    int epochs;
    int batch_size;
    double learning_rate;
};

struct training_result {
    int epochs{0};     // fewer than asked for if the network was replaced
    float loss{0.0f};  // the mean over all batches
    std::string error; // if not empty, the cycle failed
};

// Trains a terrain's network on its own thread.
//
// The thread has a private copy of the network, so nothing ever waits for training. Playing, plotting and saving
// use network(), the latest copy that the thread published. That one is on the CPU and never changes.
//
// The functions are for the main thread and return at once. Training picks up what they change between batches.
class terrain_trainer {
public:
    explicit terrain_trainer(FourierCPPN network);
    ~terrain_trainer(); // waits for the current batch at most

    const published<FourierCPPNImpl> &network() const { return m_network; }

    void set_network(FourierCPPN network); // ends the cycle in progress
    void set_dataset(torch::Tensor coords, torch::Tensor latents); // {points, dimensions}
    void use_gpu(bool value);
    void train(const training_cycle &cycle); // after the cycles that are already waiting
    std::vector<training_result> take_results(); // of the cycles that ended since the last call

private:
    published<FourierCPPNImpl> m_network;

    // Shared by the main thread and the training thread. The lock is only ever held for a moment.
    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::shared_ptr<FourierCPPNImpl> m_given; // the last network from set_network()
    torch::Tensor m_coords, m_latents;
    c10::DeviceType m_device{torch::kCPU};
    std::deque<training_cycle> m_cycles;
    std::vector<training_result> m_results{training_result{}}; // an empty one, so that patches show a loss and an epoch from the start
    bool m_stop{false};

    // Only used by the training thread.
    std::shared_ptr<FourierCPPNImpl> m_trained;      // the private copy
    std::shared_ptr<FourierCPPNImpl> m_trained_from; // the m_given that it started as
    c10::DeviceType m_trained_on{torch::kCPU};
    std::unique_ptr<torch::optim::Adam> m_optimizer;
    std::chrono::steady_clock::time_point m_published_at;

    void run();
    training_result run_cycle(const training_cycle &cycle);
    bool catch_up(bool first_batch);
    void publish();

    std::thread m_thread; // last, so that everything above exists when it starts
};
