#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

// A value that one thread replaces while others use it. A version must not change once it is published. It
// stays valid for as long as someone holds it.
template <class T>
class published {
public:
    explicit published(std::shared_ptr<T> first) : m_versions{std::move(first)} {}

    void publish(std::shared_ptr<T> version) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto unused = [](const std::shared_ptr<T> &old) { return old.use_count() == 1; };
        m_versions.erase(std::remove_if(m_versions.begin(), m_versions.end(), unused), m_versions.end());
        m_versions.push_back(std::move(version));
    }

    std::shared_ptr<T> latest() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_versions.back();
    }

    // For the audio thread, which must never wait. Keeps the version it has if someone is publishing right now.
    void update(std::shared_ptr<T> &version) const {
        std::unique_lock<std::mutex> lock(m_mutex, std::try_to_lock);
        if (lock.owns_lock()) {
            version = m_versions.back();
        }
    }

private:
    mutable std::mutex m_mutex;
    // The last one is the latest. The others were still in use, and wait here so that the audio thread never
    // has to free one.
    std::vector<std::shared_ptr<T>> m_versions;
};
