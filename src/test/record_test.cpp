#include EXTERNAL_SOURCE
#include "fake_max.h"

using namespace c74::min;
using values = std::vector<double>;

// nn.terrain.record with a ramp on its inputs: channel c at sample t is t + c * 1,000,000.
struct recorder : hosted<nn_terrain> {
    int channels, vector_size;
    long time = 0;

    recorder(int channels, int vector_size, int buffer_size = 64)
        : hosted({channels, buffer_size}), channels(channels), vector_size(vector_size) {}

    void play(int vectors) {
        for (int i = 0; i < vectors; i++) {
            std::vector<values> audio(channels, values(vector_size)), no_output;
            for (int c = 0; c < channels; c++) {
                for (int t = 0; t < vector_size; t++) {
                    audio[c][t] = time + t + c * 1e6;
                }
            }
            time += vector_size;
            perform(audio, no_output, vector_size);
        }
    }

    fake::dict* trajectories(const char* kind = "latents") { return fake::child(fake::find_dict(object().training_data), kind); }

    values recorded(const char* trajectory, const char* dimension, const char* kind = "latents") {
        auto* t = fake::child(trajectories(kind), trajectory);
        return t ? fake::numbers(t, dimension) : values{};
    }

    // The last trajectory count sent out, or -1 if none was.
    int count() { return output(1).empty() ? -1 : int(output(1).back().back()); }
};

TEST(one_vector_per_buffer) {
    recorder r(2, 32);
    r.set("record", true);
    r.play(10);
    r.set("record", false);
    CHECK((r.recorded("1", "0") == values{0, 64, 128, 192, 256}));
    CHECK((r.recorded("1", "1") == values{1e6, 1e6 + 64, 1e6 + 128, 1e6 + 192, 1e6 + 256}));
    CHECK(r.count() == 1);

    r.play(1);
    r.set("record", true);
    r.play(4);
    r.set("record", false);
    CHECK((r.recorded("2", "0") == values{352, 416}));
    CHECK(r.count() == 2);

    auto& lengths = r.output(0).back();
    CHECK(int(lengths[lengths.size() - 2]) == 5);
    CHECK(int(lengths[lengths.size() - 1]) == 2);
}

TEST(signal_vector_larger_than_buffer) {
    recorder r(1, 256);
    r.set("record", true);
    r.play(2);
    r.set("record", false);
    CHECK((r.recorded("1", "0") == values{0, 64, 128, 192, 256, 320, 384, 448}));
}

TEST(record_as_coordinates) {
    recorder r(2, 64);
    r.object().record_as = nn_terrain::tasks::coordinates;
    r.set("record", true);
    r.play(2);
    r.set("record", false);
    CHECK((r.recorded("1", "0", "coordinates") == values{0, 64}));
}

TEST(poke) {
    recorder r(2, 64);
    r.play(3);
    r.send("poke");
    CHECK((r.recorded("1", "0") == values{128}));
    r.send("poke");
    CHECK(r.count() == 2);

    r.set("record", true);
    r.send("poke"); // refused while recording
    r.set("record", false);
    CHECK(r.count() == 2);
}

TEST(empty_take_is_not_counted) {
    recorder r(2, 64);
    r.set("record", true);
    r.set("record", false);
    r.send("bang");
    CHECK(r.count() == 0);
}

TEST(clear_while_recording) {
    recorder r(2, 64);
    r.set("record", true);
    r.play(3);
    r.send("clear");
    r.play(2);
    r.set("record", false);
    CHECK((r.recorded("1", "0") == values{192, 256}));
    CHECK(r.count() == 1);
}

TEST(stops_at_record_limit) {
    recorder r(2, 64);
    r.set("record_limit", 10);
    r.set("record", true);
    std::thread([&] { r.play(15); }).join();
    CHECK(fake::sends_off_main_thread == 0);
    fake::run_main_thread();
    CHECK(r.recorded("1", "0").size() == 10);
    CHECK(!bool(r.object().record_latents));
    CHECK(r.count() == 1);
}

TEST(toggle_while_audio_runs) {
    recorder r(8, 64);
    std::atomic<bool> stop{false};
    std::thread audio([&] {
        while (!stop) {
            r.play(1);
        }
    });
    for (int i = 0; i < 400; i++) {
        r.set("record", i % 2 == 0);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        if (i % 40 == 39) {
            r.send("clear");
        }
        fake::run_main_thread();
    }
    stop = true;
    audio.join();
    fake::run_main_thread();

    bool same_length = true;
    for (auto& trajectory : r.trajectories()->order) {
        for (const char* dimension : {"1", "2", "3", "4", "5", "6", "7"}) {
            same_length &= r.recorded(trajectory.c_str(), dimension).size() == r.recorded(trajectory.c_str(), "0").size();
        }
    }
    CHECK(same_length);
    CHECK(fake::sends_off_main_thread == 0);
}

TEST(no_dimensionality) {
    hosted<nn_terrain> r(atoms{});
    r.send("poke");
    r.set("record", true);
    r.set("record", false);
    CHECK(r.output(2).empty());
}
