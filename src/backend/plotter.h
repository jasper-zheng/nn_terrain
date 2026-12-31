#pragma once

#include "backend.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

struct plot_request {
    std::shared_ptr<FourierCPPNImpl> network;
    torch::Tensor points; // {rows, columns, control dimensions}
    int first_channel;    // of the latent channels to plot
    int channel_count;
};

struct plot_result {
    torch::Tensor values; // {rows, channels, columns}
    std::string error;    // if not empty, the plot failed
};

// Computes plots on its own thread, because the main thread can't stop for as long as a large one takes. If
// requests come in faster than that, it skips to the latest. The functions are for the main thread and return
// at once.
class terrain_plotter {
public:
    terrain_plotter();
    ~terrain_plotter(); // waits for the current row at most

    void request(plot_request request);
    std::optional<plot_result> take_result(); // the latest one since the last call, if any

private:
    std::mutex m_mutex; // guards everything below, and is only ever held for a moment
    std::condition_variable m_wake;
    std::optional<plot_request> m_request;
    std::optional<plot_result> m_result;
    std::atomic<bool> m_stop{false};

    void run();
    torch::Tensor plot(const plot_request &request);

    std::thread m_thread; // last, so that everything above exists when it starts
};
