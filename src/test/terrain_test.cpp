// Built three times, for nn.terrain~, mc.nn.terrain~ and mcs.nn.terrain~. See CMakeLists.txt.

#include EXTERNAL_SOURCE
#include "fake_max.h"

#include <fstream>

using namespace c74::min;
using point = std::vector<float>;
using values = std::vector<double>;

// The objects find the package folder through their own bundle. Say it is installed in the temp folder.
extern "C" CFBundleRef CFBundleGetBundleWithIdentifier(CFStringRef) { return nullptr; }
extern "C" CFURLRef CFBundleCopyExecutableURL(CFBundleRef) {
    std::string file = fake::temp_folder().string() + "/externals/" TERRAIN_NAME ".mxo/Contents/MacOS/" TERRAIN_NAME;
    return CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8*)file.c_str(), file.size(), false);
}

const int in_dim = 2, out_dim = 5, buffer_size = 64;

// How each object lays its voices out over audio channels.
#if defined(TERRAIN_IS_MC) // one inlet/outlet per dimension, one channel per voice
const int voices = 3, signal_outlets = out_dim;
int in_channel(int voice, int dimension) { return dimension * voices + voice; }
int out_channel(int voice, int dimension) { return dimension * voices + voice; }
#elif defined(TERRAIN_IS_MCS) // one inlet/outlet per voice, one channel per dimension
const int voices = 3, signal_outlets = voices;
int in_channel(int voice, int dimension) { return voice * in_dim + dimension; }
int out_channel(int voice, int dimension) { return voice * out_dim + dimension; }
#else // one inlet/outlet per dimension
const int voices = 1, signal_outlets = out_dim;
int in_channel(int, int dimension) { return dimension; }
int out_channel(int, int dimension) { return dimension; }
#endif

const std::vector<point> points = {{0.3f, -0.7f}, {-0.2f, 0.5f}, {0.9f, 0.1f}};

static atom make_dataset(int latent_dim = out_dim, int control_dim = in_dim);

struct terrain : hosted<TERRAIN_CLASS> {
    int vector_size = 16;

    terrain(atoms args) : hosted(with_voices(args)) {
        // As Max does when audio starts
#if defined(TERRAIN_IS_MC)
        for (int inlet = 0; inlet < in_dim; inlet++) {
            call_max_method("inputchanged", inlet, voices);
        }
#elif defined(TERRAIN_IS_MCS)
        for (int inlet = 0; inlet < voices; inlet++) {
            call_max_method("inputchanged", inlet, in_dim);
        }
#endif
    }

    // in_dim, out_dim, gauss_scale, network_channel, feature_size, buffer_size
    terrain() : terrain({in_dim, out_dim, 0.1, 32, 16, buffer_size}) {}

    static atoms with_voices(atoms args) {
#ifdef TERRAIN_IS_MCS
        args.insert(args.begin(), voices);
#endif
        return args;
    }

    // Plays one signal vector with each voice held at its point. Returns the output as [channel][time].
    std::vector<values> play_vector(const std::vector<point>& at) {
        std::vector<values> in(voices * in_dim, values(vector_size)), out(voices * out_dim, values(vector_size, -1));
        for (int v = 0; v < voices; v++) {
            for (int d = 0; d < in_dim; d++) {
                std::fill(in[in_channel(v, d)].begin(), in[in_channel(v, d)].end(), at[v][d]);
            }
        }
        perform(in, out, vector_size);
        return out;
    }

    // Plays a whole buffer, so that the last vector has the latents for these points.
    std::vector<values> play(const std::vector<point>& at, int frames = buffer_size) {
        std::vector<values> out;
        for (int t = 0; t < frames; t += vector_size) {
            out = play_vector(at);
        }
        return out;
    }

    // Saves a checkpoint and returns its path.
    symbol save(const char* name) {
        set("saving_path", symbol(fake::temp_folder().string()));
        set("saving_name", symbol(name));
        send("checkpoint");
        return symbol((fake::temp_folder() / (std::string(name) + ".pt")).string());
    }

    // The arguments of the last message from the plot or log outlet that starts with `name`.
    atoms last_message(int outlet, const std::string& name) {
        auto& messages = output(outlet);
        for (auto m = messages.rbegin(); m != messages.rend(); ++m) {
            if (std::string((*m)[0]) == name) {
                return atoms(m->begin() + 1, m->end());
            }
        }
        return {};
    }
    atoms last_plot() { return last_message(signal_outlets, "dictionary"); }
    atoms last_log(const std::string& name) { return last_message(signal_outlets + 1, name); }
    fake::dict* last_summary() { return fake::named_dicts.at(std::string(last_log("summary").at(1))); }

    // Trains with one "train" message and waits for its loss.
    float train() {
        const int before = object().m_total_epochs;
        send("train");
        wait_for_epoch(before + int(object().epoch_per_cycle));
        return last_log("loss")[0];
    }
    void wait_for_epoch(int epoch) {
        const bool reached = fake::wait_until([&] {
            auto last = last_log("epoch");
            return !last.empty() && int(last[0]) == epoch;
        });
        CHECK(reached);
    }

    // Starts a "train" message that goes on until the test ends it, and waits until it changed what plays.
    void train_without_end() {
        set("enable_terrain", true);
        send("dictionary", {make_dataset()});
        set("training_epoch", 100000000);
        const auto before = play(points);
        send("train");
        const bool started = fake::wait_until([&] { return play(points) != before; });
        CHECK(started);
    }
};

// The network in a checkpoint, loaded without the external.
struct checkpoint {
    FourierCPPN network{nullptr};
    std::map<std::string, float> settings;

    checkpoint(symbol file) {
        torch::serialize::InputArchive archive;
        archive.load_from(std::string(file));
        for (const char* key : {"m_in_dim", "m_out_dim", "m_cmax", "m_gauss_scale", "m_mapping_size"}) {
            torch::Tensor value;
            archive.read(key, value);
            settings[key] = value.item<float>();
        }
        network = FourierCPPN(terrain_shape{int(settings["m_in_dim"]), int(settings["m_out_dim"]), int(settings["m_cmax"]), settings["m_gauss_scale"], int(settings["m_mapping_size"])});
        network->load(archive);
    }

    std::vector<float> latent(point p) {
        torch::NoGradGuard no_grad;
        auto out = network->forward(torch::from_blob(p.data(), {1, in_dim})).contiguous();
        return {out.data_ptr<float>(), out.data_ptr<float>() + out.numel()};
    }
};

static bool near(double a, double b, double tolerance = 1e-5) { return std::abs(a - b) < tolerance; }

// Whether every voice holds the network's latent for its point.
static bool plays(const std::vector<values>& out, checkpoint& expected, const std::vector<point>& at) {
    bool same = true;
    for (int v = 0; v < voices; v++) {
        auto latent = expected.latent(at[v]);
        for (int d = 0; d < out_dim; d++) {
            for (double sample : out[out_channel(v, d)]) {
                same &= std::abs(sample - latent[d]) < 1e-5;
            }
        }
    }
    return same;
}

static bool silent(const std::vector<values>& out) {
    bool all_zero = true;
    for (auto& channel : out) {
        for (double sample : channel) {
            all_zero &= sample == 0;
        }
    }
    return all_zero;
}

// Two trajectories on a circle, with latents that are a simple function of the coordinates.
static float expected_latent(point p, int dimension) { return 0.5f * p[dimension % 2] + 0.1f * dimension; }

static std::vector<point> circle(int trajectory) {
    std::vector<point> result;
    for (int i = 0; i < 32; i++) {
        const float angle = (i + 32 * trajectory) * 2 * M_PI / 64;
        result.push_back({0.8f * std::cos(angle), 0.8f * std::sin(angle)});
    }
    return result;
}

static atom make_dataset(int latent_dim, int control_dim) {
    auto *dataset = new min_dict, *coordinates = new min_dict, *latents = new min_dict;
    for (int trajectory = 0; trajectory < 2; trajectory++) {
        auto *c = new min_dict, *l = new min_dict;
        auto add = [&](min_dict* to, int dimension, auto value_at) {
            atoms list;
            for (auto& p : circle(trajectory)) {
                list.push_back(value_at(p));
            }
            c74::max::dictionary_appendatoms(to->m_instance, symbol(dimension), list.size(), &list[0]);
        };
        for (int d = 0; d < control_dim; d++) add(c, d, [&](point p) { return p[d]; });
        for (int d = 0; d < latent_dim; d++) add(l, d, [&](point p) { return expected_latent(p, d); });
        (*coordinates)[trajectory + 1] = *c;
        (*latents)[trajectory + 1] = *l;
    }
    (*dataset)["coordinates"] = *coordinates;
    (*dataset)["latents"] = *latents;
    return atom(dataset->m_instance);
}

TEST(each_voice_plays_its_own_latent) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    CHECK(plays(t.play(points), saved, points));
}

TEST(latents_change_once_per_buffer) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    const std::vector<point> next = {points[1], points[2], points[0]};
    t.play(points);
    for (int time = t.vector_size; time < buffer_size; time += t.vector_size) {
        CHECK(plays(t.play_vector(next), saved, points));
    }
    CHECK(plays(t.play_vector(next), saved, next));
}

TEST(signal_vector_as_large_as_the_buffer) {
    terrain t;
    t.vector_size = buffer_size;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    CHECK(plays(t.play_vector(points), saved, points));
}

TEST(signal_vector_larger_than_the_buffer) {
    terrain t;
    t.vector_size = buffer_size * 4;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    CHECK(plays(t.play_vector(points), saved, points));
    CHECK(plays(t.play_vector(points), saved, points));
}

TEST(holds_its_place_while_disabled) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    const std::vector<point> next = {points[1], points[2], points[0]};
    t.play(points);
    t.play_vector(next);
    t.set("enable_terrain", false);
    t.play(next);
    t.set("enable_terrain", true);
    for (int i = 0; i < 2; i++) {
        CHECK(plays(t.play_vector(next), saved, points));
    }
    CHECK(plays(t.play_vector(next), saved, next));
}

// Max asks an object how many channels each outlet has, and tells it when an inlet's channel count changes.
TEST(multichannel_negotiation) {
    terrain t;
    t.set("enable_terrain", true);
#if defined(TERRAIN_IS_MC)
    checkpoint saved(t.save("untrained"));
    CHECK(t.call_max_method("multichanneloutputs", 0, 0) == 3);
    CHECK(t.call_max_method("multichanneloutputs", out_dim, 0) == 1); // the dictionary outlet
    CHECK(t.call_max_method("inputchanged", 1, 3) == 0);              // no change
    CHECK(t.call_max_method("inputchanged", 0, 2) == 1);
    CHECK(t.call_max_method("multichanneloutputs", 0, 0) == 2); // as many voices as the inlet with the fewest channels

    std::vector<values> in = {values(64, 0.1), values(64, 0.2), values(64, 0.3), values(64, 0.4), values(64, 0.5)};
    std::vector<values> out(out_dim * 2, values(64));
    t.perform(in, out, 64);
    for (int d = 0; d < out_dim; d++) {
        CHECK(near(out[d * 2][0], saved.latent({0.1f, 0.3f})[d]));
        CHECK(near(out[d * 2 + 1][0], saved.latent({0.2f, 0.4f})[d]));
    }
#elif defined(TERRAIN_IS_MCS)
    CHECK(t.call_max_method("multichanneloutputs", 0, 0) == out_dim);
    CHECK(t.call_max_method("multichanneloutputs", voices, 0) == 1); // the dictionary outlet
    CHECK(t.call_max_method("inputchanged", 0, in_dim) == 0);
    CHECK(!fake::posted("invalid channel number"));
    CHECK(t.call_max_method("inputchanged", 1, 3) == 0);
    CHECK(fake::posted("invalid channel number for input 1; should be 2"));

    // An unconnected inlet has one channel. It and an extra channel must not shift the other voices.
    checkpoint saved(t.save("untrained"));
    t.call_max_method("inputchanged", 0, 1);
    std::vector<values> in = {values(64, 0), values(64, 0.3), values(64, 0.4), values(64, 0.9), values(64, 0.5), values(64, 0.6)};
    std::vector<values> out(voices * out_dim, values(64));
    t.perform(in, out, 64);
    for (int d = 0; d < out_dim; d++) {
        CHECK(near(out[out_channel(0, d)][0], saved.latent({0, 0})[d]));
        CHECK(near(out[out_channel(1, d)][0], saved.latent({0.3f, 0.4f})[d]));
        CHECK(near(out[out_channel(2, d)][0], saved.latent({0.5f, 0.6f})[d]));
    }
#else
    CHECK(!t.has_max_method("multichanneloutputs") && !t.has_max_method("inputchanged"));
#endif
}

// Max tells the main thread about new cables while the audio thread may still play the old signal chain.
TEST(cables_change_while_playing) {
    terrain t;
    if (!t.has_max_method("inputchanged")) {
        SKIP("not a multichannel object");
    }
    const int inlets = t.object().m_inlets.size(), usual_channels = voices * in_dim / inlets;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    std::atomic<bool> stop{false}, bad_sample{false};
    std::thread audio([&] {
        while (!stop) {
            for (auto& channel : t.play(points)) { // always all the voices
                for (double sample : channel) {
                    bad_sample = bad_sample || !(std::abs(sample) <= 100);
                }
            }
        }
    });
    for (int i = 0; i < 2000; i++) {
        t.call_max_method("inputchanged", i % inlets, 1 + i % 5);
        t.call_max_method("multichanneloutputs", 0, 0);
    }
    for (int inlet = 0; inlet < inlets; inlet++) {
        t.call_max_method("inputchanged", inlet, usual_channels);
    }
    stop = true;
    audio.join();
    CHECK(!bad_sample);
    CHECK(plays(t.play(points), saved, points));

#ifdef TERRAIN_IS_MC // An old chain with more channels than the new layout gets silence in the rest.
    t.call_max_method("inputchanged", 0, 1);
    auto out = t.play(points);
    CHECK(out[out_dim][0] == 0 && out[voices * out_dim - 1][0] == 0);
#endif
}

TEST(silent_until_enabled) {
    terrain t;
    CHECK(silent(t.play(points)));
    t.set("enable_terrain", true);
    CHECK(!silent(t.play(points)));
    t.set("enable_terrain", false);
    CHECK(silent(t.play(points)));
}

TEST(bad_arguments_leave_it_disabled) {
    for (atoms args : {atoms{}, atoms{0, 5}, atoms{2, 5000}, atoms{2, symbol("five")}, atoms{2, 5, 0.1, 0}, atoms{2, 5, 0.1, 32, 8}}) {
        hosted<TERRAIN_CLASS> t(terrain::with_voices(args));
        t.set("enable_terrain", true);
        CHECK(!bool(t.object().enable_cppn));
    }
}

TEST(messages_to_a_disabled_object) {
    hosted<TERRAIN_CLASS> t({});
    for (const char* message : {"train", "model_summary", "dataset_summary", "checkpoint"}) {
        fake::console.clear();
        t.send(message);
        CHECK(fake::posted("isn't set up"));
    }
    for (auto& [message, args] : std::vector<std::pair<std::string, atoms>>{
             {"new", {0.1, 32, 16}}, {"dictionary", {make_dataset()}}, {"plot_interval", {-1., 1., 1., -1., 4, 3}}}) {
        fake::console.clear();
        t.send(message, args);
        CHECK(fake::posted("isn't set up"));
    }
}

TEST(gauss_scale_of_integer_zero) {
    terrain t({in_dim, out_dim, 0, 32});
    t.set("enable_terrain", true);
    CHECK(bool(t.object().enable_cppn));
    CHECK(checkpoint(t.save("smooth")).settings["m_gauss_scale"] == 0);
}

TEST(missing_checkpoint_is_refused) {
    hosted<TERRAIN_CLASS> t(terrain::with_voices({symbol("missing")}));
    CHECK(!t.created());
}

TEST(train_learns_the_dataset) {
    torch::manual_seed(1);
    terrain t;
    t.set("enable_terrain", true);
    t.set("training_epoch", 20);
    t.set("training_batchsize", 8);
    t.send("dictionary", {make_dataset()});
    CHECK(std::string(t.last_log("dataset")[0]) == "dictionary");

    const float first_loss = t.train();
    CHECK(float(t.last_log("dataset_length")[0]) == 64);
    float loss = first_loss;
    for (int i = 0; i < 20 && loss > 1e-3; i++) {
        loss = t.train();
    }
    CHECK(loss < first_loss && loss <= 1e-3);

    const point p = circle(0)[5];
    auto out = t.play({p, p, p});
    for (int v = 0; v < voices; v++) {
        for (int d = 0; d < out_dim; d++) {
            CHECK(near(out[out_channel(v, d)].back(), expected_latent(p, d), 0.15));
        }
    }
    CHECK(fake::sends_off_main_thread == 0);
}

TEST(dataset_of_another_dimension_is_refused) {
    terrain t;
    t.send("dictionary", {make_dataset(out_dim - 1)});
    t.send("train");
    t.send("dataset_summary");
    CHECK(t.last_log("dataset_length").empty());
    CHECK(t.last_log("summary").empty());
}

TEST(coordinates_with_too_few_dimensions_are_refused) {
    terrain t;
    t.send("dictionary", {make_dataset(out_dim, in_dim - 1)});
    t.send("train");
    t.send("dataset_summary");
    CHECK(t.last_log("dataset_length").empty());
    CHECK(fake::posted("coordinates dimension 1 is less than control_dim 2"));
}

TEST(uneven_lists_use_the_shortest) {
    terrain t;
    auto dataset = make_dataset();
    auto* coordinates = fake::child(fake::as_dict(min_dict(dataset).m_instance), "coordinates");
    fake::child(coordinates, "1")->entries["1"].resize(20); // of 32 points
    t.send("dictionary", {dataset});
    t.send("dataset_summary");
    CHECK((fake::numbers(t.last_summary(), "dataset_len") == values{20 + 32}));
}

TEST(dictionary_that_is_not_a_dataset) {
    terrain t;
    min_dict other;
    other["coordinates"] = 5;
    other["dataset_len"] = 64;
    t.send("dictionary", {atom(other.m_instance)});
    CHECK(fake::posted("coordinates isn't a dictionary"));
    CHECK(fake::posted("unknown key: dataset_len"));
    t.send("dictionary", {atom(static_cast<c74::max::t_object*>(nullptr))}); // what Min sends if Max doesn't know the name
    CHECK(fake::posted("no dictionary in atom"));
}

// The most that one "train" message moves any weight.
static float largest_step(terrain& t) {
    checkpoint before(t.save("before"));
    t.train();
    checkpoint after(t.save("after"));
    float largest = 0;
    for (auto& weights : after.network->named_parameters()) {
        largest = std::max(largest, (weights.value() - before.network->named_parameters()[weights.key()]).abs().max().item<float>());
    }
    return largest;
}

TEST(training_settings_apply_to_the_next_train) {
    terrain t;
    t.send("dictionary", {make_dataset()});
    t.set("training_epoch", 1);
    t.set("training_batchsize", 128); // the whole dataset, so one step. Adam's first step is the learning rate.
    t.set("training_lr", 0.05);
    CHECK(near(largest_step(t), 0.05, 0.005));
    t.set("training_lr", 0.0001);
    CHECK(largest_step(t) < 0.0005);
    t.set("training_batchsize", 4); // 16 steps
    CHECK(largest_step(t) > 0.0005);
}

TEST(dataset_summary) {
    terrain t;
    t.send("dictionary", {make_dataset()});
    t.send("dataset_summary");
    auto* summary = t.last_summary();
    CHECK((fake::numbers(summary, "dataset_len") == values{64}));
    CHECK((fake::numbers(fake::child(summary, "coordinates"), "shape") == values{64, in_dim}));
    CHECK((fake::numbers(fake::child(summary, "latents"), "shape") == values{64, out_dim}));
    auto range = fake::numbers(fake::child(summary, "coordinates"), "range");
    CHECK(near(range[0], -0.8) && near(range[1], 0.8));
}

TEST(model_summary) {
    terrain t;
    t.send("model_summary");
    auto* summary = t.last_summary();
    CHECK((fake::numbers(summary, "input_dimension") == values{in_dim}));
    CHECK((fake::numbers(summary, "output_dimension") == values{out_dim}));
    CHECK((fake::numbers(summary, "number_of_channels") == values{32}));
    CHECK((fake::numbers(summary, "features_size") == values{16}));
    CHECK(near(fake::numbers(summary, "gaussian_scale")[0], 0.1));

    double parameters = 0;
    for (auto& weights : checkpoint(t.save("untrained")).network->parameters()) {
        parameters += weights.numel();
    }
    CHECK((fake::numbers(summary, "number_of_parameters") == values{parameters}));
}

// Plots x from -1 to 1 in 4 columns, and y from 1 to -1 in 3 rows.
static fake::dict* plot(terrain& t, int latent_channel) {
    fake::run_clocks();
    const size_t before = t.output(signal_outlets).size();
    t.send("plot_interval", {-1., 1., 1., -1., 4, 3, latent_channel});
    CHECK(fake::wait_until([&] { return t.output(signal_outlets).size() > before; }));
    return fake::child(fake::named_dicts.at(std::string(t.last_plot()[0])), "terrain");
}

TEST(plot_interval) {
    terrain t;
    auto* rows = plot(t, 3);
    CHECK((rows->order == std::vector<std::string>{"0", "1", "2"}));
    CHECK(fake::numbers(rows, "0").size() == 4);
}

TEST(plot_draws_the_latest_request) {
    terrain t;
    checkpoint saved(t.save("untrained"));
    for (int i = 0; i < 200; i++) {
        t.send("plot_interval", {-1., 1., 1. + i, -1., 60, 60, 3});
    }
    CHECK(fake::wait_until([&] {
        auto plot = t.last_plot();
        if (plot.empty()) return false;
        auto last = fake::numbers(fake::child(fake::named_dicts.at(std::string(plot[0])), "terrain"), "0");
        return last.size() == 60 && near(last[59], saved.latent({-1 + 201 / 60.f * 59, 1})[3], 1e-4);
    }));
    CHECK(t.output(signal_outlets).size() < 100);
}

// A patch may read the dictionary of a plot at any time until the next one is sent.
TEST(a_plot_stays_complete_until_the_next) {
    terrain t;
    auto* rows = plot(t, 3);
    const auto before = fake::numbers(rows, "0");
    t.send("plot_interval", {-2., 2., 2., -2., 4, 3, 3});
    std::this_thread::sleep_for(std::chrono::milliseconds(300)); // enough to compute it
    CHECK(rows->order.size() == 3 && fake::numbers(rows, "0") == before);
    fake::run_clocks();
    CHECK(rows->order.size() == 3 && fake::numbers(rows, "0") != before);
}

TEST(plot_with_three_control_dimensions_is_an_error) {
    terrain t({3, out_dim, 0.1, 32, 16, buffer_size});
    t.send("plot_interval", {-1., 1., 1., -1., 4, 3, 0});
    CHECK(fake::wait_until([&] { return fake::posted("error: plot_interval: "); }));
}

TEST(plot_multi_channel) {
    terrain t;
    t.set("plot_multi_channel", true);
    auto* rows = plot(t, 0);
    CHECK((rows->order == std::vector<std::string>{"0", "1", "2"}));
    CHECK((fake::child(rows, "0")->order == std::vector<std::string>{"0", "1", "2", "3"}));
    CHECK(fake::numbers(fake::child(rows, "0"), "3").size() == 4);
}

TEST(plot_multi_channel_with_four_latents) {
    terrain t({in_dim, 4, 0.1, 32, 16, buffer_size});
    t.set("plot_multi_channel", true);
    t.send("plot_interval", {-1., 1., 1., -1., 4, 3, 0});
    const int plot_outlet = t.object().m_outlets.size() - 2;
    CHECK(fake::wait_until([&] { return !t.last_message(plot_outlet, "dictionary").empty(); }));
    auto* rows = fake::child(fake::named_dicts.at(std::string(t.last_message(plot_outlet, "dictionary")[0])), "terrain");
    CHECK(fake::child(rows, "0") && fake::child(rows, "0")->order.size() == 4);
}

TEST(plot_values) {
    terrain t;
    checkpoint saved(t.save("untrained"));
    auto expected = [&](int x, int y, int channel) { return saved.latent({-1 + x * 0.5f, 1 - y * 2 / 3.f})[channel]; };
    auto* rows = plot(t, 3);
    for (int y = 0; y < 3; y++) {
        for (int x = 0; x < 4; x++) {
            CHECK(near(fake::numbers(rows, std::to_string(y))[x], expected(x, y, 3)));
        }
    }
    t.set("plot_multi_channel", true);
    rows = plot(t, 0);
    for (int channel = 0; channel < 4; channel++) {
        CHECK(near(fake::numbers(fake::child(rows, "2"), std::to_string(channel))[1], expected(1, 2, channel)));
    }
}

TEST(checkpoint_reopens_as_the_same_terrain) {
    terrain t;
    auto file = t.save("saved");
    checkpoint saved(file);
    CHECK(saved.settings["m_cmax"] == 32 && saved.settings["m_mapping_size"] == 16);

    terrain reopened({file});
    reopened.set("enable_terrain", true);
    CHECK(plays(reopened.play(points, 2048), saved, points)); // 2048 is the default buffer size
}

TEST(new_replaces_the_model) {
    terrain t;
    t.set("enable_terrain", true);
    auto file = t.save("first");
    checkpoint first(file);

    t.send("new", {0.5, 16, 24}); // gaussian_scale, network_channel, feature_size
    checkpoint second(t.save("second"));
    CHECK(second.settings["m_cmax"] == 16 && second.settings["m_mapping_size"] == 24);
    CHECK(plays(t.play(points), second, points));

    t.send("new", {file});
    CHECK(plays(t.play(points), first, points));
}

TEST(new_refuses_other_dimensions) {
    symbol file;
    {
        terrain other({in_dim, out_dim + 1, 0.1, 16, 24, buffer_size});
        file = other.save("other");
    }
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    t.send("new", {file});
    CHECK(fake::posted("has 2 control and 6 latent dimensions, but this terrain has 2 and 5"));

    // and carries on as before
    CHECK(plays(t.play(points), saved, points));
    checkpoint again(t.save("again"));
    CHECK(again.settings == saved.settings);
}

TEST(new_that_fails_keeps_the_network) {
    std::ofstream(fake::temp_folder() / "broken.pt") << "not a checkpoint";
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    for (atoms args : {atoms{symbol("missing")}, atoms{symbol("x")}, atoms{symbol((fake::temp_folder() / "broken").string())},
                       atoms{0.1, -1, 16}, atoms{0.1, 32, -1}, atoms{5}, atoms{0.1, 32}}) {
        fake::console.clear();
        t.send("new", args);
        CHECK(fake::posted("error: "));
        CHECK(plays(t.play(points), saved, points));
    }
    CHECK(checkpoint(t.save("again")).settings == saved.settings);
}

TEST(train_after_new) {
    terrain t;
    t.send("dictionary", {make_dataset()});
    t.train();
    t.send("new", {0.1, 16, 24});
    t.train();
    CHECK(float(t.last_log("loss")[0]) > 0);
}

TEST(plot_after_new) {
    terrain t;
    auto before = fake::numbers(plot(t, 3), "0");
    t.send("new", {0.1, 16, 24});
    checkpoint second(t.save("second"));
    auto after = fake::numbers(plot(t, 3), "0"); // the same interval
    CHECK(after != before);
    CHECK(near(after[0], second.latent({-1, 1})[3]));
}

// As with audio on and a long "train" running, which both use the network from their own threads.
TEST(new_and_gpu_while_playing_and_training) {
    terrain t;
    t.set("enable_terrain", true);
    t.send("dictionary", {make_dataset()});
    std::atomic<bool> stop{false};
    std::thread audio([&] {
        while (!stop) {
            t.play_vector(points);
        }
    });
    for (int i = 0; i < 30; i++) {
        t.send("train");
        t.send("new", {0.1, 32 + i % 2, 16});
        t.set("gpu", false);
        t.send("checkpoint");
        fake::run_clocks();
    }
    stop = true;
    audio.join();
    checkpoint saved(t.save("last"));
    CHECK(fake::sends_off_main_thread == 0);
}

TEST(new_ends_the_training_in_progress) {
    terrain t;
    auto file = t.save("first");
    checkpoint first(file);
    t.train_without_end();
    t.send("new", {file});
    CHECK(plays(t.play(points), first, points)); // at once
    const size_t messages = t.output(signal_outlets + 1).size();
    CHECK(fake::wait_until([&] { return t.output(signal_outlets + 1).size() > messages; })); // the loss so far
    CHECK(int(t.last_log("epoch")[0]) < 100000000);
    CHECK(plays(t.play(points), first, points));
}

TEST(playing_goes_on_while_training) {
    terrain t;
    t.train_without_end();

    // The latents follow the control points in every single buffer,
    const std::vector<point> others = {points[1], points[2], points[0]};
    int followed = 0;
    auto last = t.play(others);
    for (int i = 0; i < 200; i++) {
        auto next = t.play(i % 2 ? others : points);
        followed += next != last;
        last = next;
    }
    CHECK(followed == 200);

    // and the training shows while it goes on.
    int changed = 0;
    last = t.play(points);
    for (int i = 0; i < 20; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        auto next = t.play(points);
        changed += next != last;
        last = next;
    }
    CHECK(changed >= 15);
}

TEST(what_plays_after_training_is_what_is_saved) {
    terrain t;
    t.set("enable_terrain", true);
    t.send("dictionary", {make_dataset()});
    t.train();
    checkpoint trained(t.save("trained"));
    CHECK(plays(t.play(points), trained, points));
    t.train();
    CHECK(!plays(t.play(points), trained, points));
}

TEST(checkpoints_while_training_are_complete) {
    terrain t;
    t.train_without_end();
    for (int i = 0; i < 20; i++) {
        checkpoint saved(t.save("during"));
        for (float value : saved.latent(points[0])) {
            CHECK(std::isfinite(value));
        }
    }
    CHECK(!fake::posted("error"));
}

TEST(deleting_while_training_does_not_wait_for_the_end) {
    auto t = std::make_unique<terrain>();
    t->train_without_end();
    const auto start = std::chrono::steady_clock::now();
    t.reset();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
}

TEST(every_train_message_reports_its_own_loss) {
    terrain t;
    t.send("dictionary", {make_dataset()});
    fake::run_clocks();
    for (int i = 0; i < 5; i++) {
        t.send("train");
    }
    t.wait_for_epoch(50);
    values epochs;
    std::set<double> losses;
    for (auto& message : t.output(signal_outlets + 1)) {
        if (std::string(message[0]) == "epoch") epochs.push_back(double(message[1]));
        if (std::string(message[0]) == "loss") losses.insert(double(message[1]));
    }
    CHECK((epochs == values{0, 10, 20, 30, 40, 50})); // patches show 0 from the start
    CHECK(losses.size() == 6);
}

TEST(short_names) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("a")); // a.pt
    t.send("new", {0.1, 16, 24});
    t.send("new", {symbol("a")});
    CHECK(fake::posted("can't load a.pt")); // not in Max's search path, but no crash
}

TEST(failed_checkpoint_says_why) {
    terrain t;
    auto folder = fake::temp_folder() / "gone";
    std::filesystem::create_directory(folder);
    t.set("saving_path", symbol(folder.string()));
    std::filesystem::remove(folder);
    t.send("checkpoint");
    CHECK(fake::posted("error saving the model"));
    CHECK(!fake::posted("error saving the model: std::exception"));
}

static size_t gpu_memory() { return at::detail::getMPSHooks().getCurrentAllocatedMemory(); }

TEST(gpu_on) {
    if (!torch::hasMPS()) {
        SKIP("no GPU");
    }
    terrain t;
    t.set("enable_terrain", true);
    t.send("dictionary", {make_dataset()});
    t.set("gpu", true);
    const float first_loss = t.train();
    CHECK(gpu_memory() > 0);
    float loss = first_loss;
    for (int i = 0; i < 5; i++) {
        loss = t.train();
    }
    CHECK(loss < first_loss);

    // Playing, plotting and saving all use the trained network,
    checkpoint trained(t.save("trained"));
    CHECK(plays(t.play(points), trained, points));
    CHECK(near(fake::numbers(plot(t, 3), "0")[0], trained.latent({-1, 1})[3]));

    // and a new network trains on the GPU too.
    t.send("new", {0.1, 16, 24});
    checkpoint second(t.save("second"));
    CHECK(plays(t.play(points), second, points));
    t.train();
    CHECK(gpu_memory() > 0);
    CHECK(!fake::posted("error"));
}

TEST(gpu_while_training) {
    if (!torch::hasMPS()) {
        SKIP("no GPU");
    }
    terrain t;
    t.train_without_end();
    for (bool gpu : {true, false, true}) {
        t.set("gpu", gpu);
        CHECK(fake::wait_until([&] { return !gpu || gpu_memory() > 0; }));
        auto before = t.play(points);
        CHECK(fake::wait_until([&] { return t.play(points) != before; })); // goes on
    }
    CHECK(!fake::posted("error"));
}

TEST(gpu_after_new) {
    terrain t;
    t.send("new", {0.1, 16, 24});
    t.set("gpu", false);
    CHECK(!fake::posted("error"));
}

TEST(gpu_off) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    t.set("gpu", false);
    CHECK(plays(t.play(points), saved, points));
}
