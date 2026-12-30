#pragma once
#include <algorithm>
#include <mutex>
#include <vector>

// One recorded trajectory, indexed [dimension][time].
using trajectory = std::vector<std::vector<float>>;

// Records a multichannel signal as vectors, one per block of `block_size` samples. A vector holds
// the first sample of its block and is recorded once the block is complete.
//
// The audio thread calls process(). Everything else is called from the main thread. They share only
// the take in progress, and the mutex is held just long enough to append to it or swap it out.
class trajectory_recorder {
public:
    trajectory_recorder(int dimensions, int block_size)
        : m_block_size{block_size}, m_latest(dimensions), m_take(dimensions) {}

    // Records every completed block until stop(), or until `limit` vectors are recorded.
    // Returns true if this call reached the limit.
    bool process(double* const* input, long frames, int limit) {
        std::lock_guard lock{m_mutex};
        bool reached_limit = false;
        for (long offset = 0; offset < frames;) {
            if (m_phase == 0) {
                for (size_t c = 0; c < m_latest.size(); c++) {
                    m_latest[c] = static_cast<float>(input[c][offset]);
                }
            }
            const long step = std::min(m_block_size - m_phase, frames - offset);
            offset += step;
            m_phase += step;
            if (m_phase < m_block_size) {
                break;
            }
            m_phase = 0;
            if (m_recording) {
                for (size_t c = 0; c < m_latest.size(); c++) {
                    m_take[c].push_back(m_latest[c]);
                }
                reached_limit = m_take[0].size() >= static_cast<size_t>(limit);
                m_recording = !reached_limit;
            }
        }
        return reached_limit;
    }

    // Starts a new take. Memory for `limit` vectors is reserved here so process() doesn't allocate.
    void start(int limit) {
        trajectory take(m_latest.size());
        for (auto& dimension : take) {
            dimension.reserve(limit);
        }
        std::lock_guard lock{m_mutex};
        m_take.swap(take);
        m_phase = 0;
        m_recording = true;
    }

    // Ends the take and returns what it recorded.
    trajectory stop() {
        trajectory take(m_latest.size());
        std::lock_guard lock{m_mutex};
        m_take.swap(take);
        m_recording = false;
        return take;
    }

    // Empties the take. If it is still recording, it carries on from here.
    void clear() {
        std::lock_guard lock{m_mutex};
        for (auto& dimension : m_take) {
            dimension.clear();
        }
    }

    bool recording() {
        std::lock_guard lock{m_mutex};
        return m_recording;
    }

    // The most recently sampled vector.
    std::vector<float> latest() {
        std::lock_guard lock{m_mutex};
        return m_latest;
    }

private:
    const long m_block_size;
    std::mutex m_mutex;
    std::vector<float> m_latest;
    trajectory m_take;
    long m_phase{0};
    bool m_recording{false};
};
