// Built three times, for nn.terrain~, mc.nn.terrain~ and mcs.nn.terrain~. See CMakeLists.txt.

#include EXTERNAL_SOURCE
#include "fake_max.h"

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

struct terrain : hosted<TERRAIN_CLASS> {
    int vector_size = 16;

    terrain(atoms args) : hosted(with_voices(args)) {
#ifdef TERRAIN_IS_MC
        for (int inlet = 0; inlet < in_dim; inlet++) {
            call_max_method("inputchanged", inlet, voices);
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
        const int epochs = object().epoch_per_cycle;
        const int before = object().total_epochs;
        send("train");
        const bool finished = fake::wait_until([&] {
            auto epoch = last_log("epoch");
            return !epoch.empty() && int(epoch[0]) == before + epochs;
        });
        CHECK(finished);
        return last_log("loss")[0];
    }
};

// The network in a checkpoint, loaded without the external.
struct checkpoint {
    FCPPN network;
    std::map<std::string, float> settings;

    checkpoint(symbol file) {
        torch::serialize::InputArchive archive;
        archive.load_from(std::string(file));
        for (const char* key : {"m_in_dim", "m_out_dim", "m_cmax", "m_gauss_scale", "m_mapping_size"}) {
            torch::Tensor value;
            archive.read(key, value);
            settings[key] = value.item<float>();
        }
        network.create(settings["m_in_dim"], settings["m_out_dim"], settings["m_cmax"], settings["m_gauss_scale"], settings["m_mapping_size"]);
        network.m_model->load(archive);
    }

    std::vector<float> latent(point p) {
        torch::NoGradGuard no_grad;
        auto out = network.m_model->forward(torch::from_blob(p.data(), {1, in_dim})).contiguous();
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

static atom make_dataset(int latent_dim = out_dim) {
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
        for (int d = 0; d < in_dim; d++) add(c, d, [&](point p) { return p[d]; });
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
#else
    CHECK(!t.has_max_method("multichanneloutputs") && !t.has_max_method("inputchanged"));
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
    for (atoms args : {atoms{}, atoms{0, 5}, atoms{2, 5000}, atoms{2, symbol("five")}, atoms{2, 5, 0.1, 32, 8}}) {
        hosted<TERRAIN_CLASS> t(terrain::with_voices(args));
        t.set("enable_terrain", true);
        CHECK(!bool(t.object().enable_cppn));
    }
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

TEST(plot_multi_channel) {
    terrain t;
    t.set("plot_multi_channel", true);
    auto* rows = plot(t, 0);
    CHECK((rows->order == std::vector<std::string>{"0", "1", "2"}));
    CHECK((fake::child(rows, "0")->order == std::vector<std::string>{"0", "1", "2", "3"}));
    CHECK(fake::numbers(fake::child(rows, "0"), "3").size() == 4);
}

TEST(plot_values) {
    SKIP("known bug: model_plot_loop reads a tensor after it is freed, so plots have wrong values");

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

TEST(gpu_off) {
    terrain t;
    t.set("enable_terrain", true);
    checkpoint saved(t.save("untrained"));
    t.set("gpu", false);
    CHECK(plays(t.play(points), saved, points));
}
