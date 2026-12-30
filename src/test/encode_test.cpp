#include EXTERNAL_SOURCE
#include "fake_max.h"
#include <fstream>

using namespace c74::min;
using values = std::vector<double>;

// Saves a stand-in encoder. Its latent is the first sample of each frame, so a latent shows which audio it came from.
static symbol make_encoder(const std::string& name, int latent_dim, int ratio, bool with_params = true) {
    torch::jit::Module m(name);
    m.define("def encode(self, x):\n"
             "  y = x[:, :1, ::" + std::to_string(ratio) + "]\n"
             "  return y.repeat(1, " + std::to_string(latent_dim) + ", 1)\n");
    if (with_params) {
        m.register_buffer("encode_params", torch::tensor({1.0, 1.0, double(latent_dim), double(ratio)}));
    }
    auto file = fake::temp_folder() / (name + ".ts");
    m.save(file.string());
    return symbol(file.string());
}

static symbol temp_file(const char* name) { return symbol((fake::temp_folder() / name).string()); }

struct encoder : hosted<nn_terrain> {
    using hosted::hosted;

    // Buffers a and b are exact multiples of the encoder's 64 samples, c isn't. Each holds one repeated value.
    static void add_buffers() {
        fake::add_buffer("a", 640, 1);
        fake::add_buffer("b", 640, 2);
        fake::add_buffer("c", 650, 3);
        fake::add_buffer("d", 128, 4);
    }

    void append(std::initializer_list<const char*> names) {
        for (auto* name : names) {
            send("append", {symbol(name)});
        }
    }

    // What nn.terrain.record and the patches send: {"buffers": {"1": name, "2": name, ...}}.
    void send_buffer_dictionary(std::initializer_list<const char*> names) {
        auto* buffers = new min_dict;
        int key = 1;
        for (auto* name : names) {
            (*buffers)[key++] = name;
        }
        auto* message = new min_dict;
        (*message)["buffers"] = *buffers;
        send("dictionary", {atom(message->m_instance)});
    }

    values latents(int trajectory, int dimension = 0) {
        auto* all = fake::child(fake::find_dict(object().training_data), "latents");
        auto* one = fake::child(all, std::to_string(trajectory));
        return one ? fake::numbers(one, std::to_string(dimension)) : values{};
    }

    // The buffer pool as "key=name key=name".
    std::string pool() {
        auto* d = fake::find_dict(object().buffer_dict);
        std::string text;
        for (auto& key : d->order) {
            text += (text.empty() ? "" : " ") + key + "=" + fake::text(d, key);
        }
        return text;
    }

    // The last list of trajectory lengths sent out.
    std::vector<int> lengths() {
        std::vector<int> result;
        for (auto& a : output(1).back()) {
            result.push_back(int(a));
        }
        return result;
    }
};

using ints = std::vector<int>;

static bool equal(const values& latents, size_t count, double value) {
    bool same = latents.size() == count;
    for (double latent : latents) {
        same &= std::abs(latent - value) < 1e-6;
    }
    return same;
}

TEST(latents_line_up_with_buffers) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a", "b", "c", "d"});
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 1));
    CHECK(equal(e.latents(2), 10, 2));
    CHECK(equal(e.latents(3), 11, 3));
    CHECK(equal(e.latents(4, 3), 2, 4));
    CHECK((e.lengths() == ints{10, 10, 11, 2}));
}

TEST(long_buffer) { // more samples than a float can count
    encoder::add_buffers();
    fake::add_buffer("long", 2048L * 28125 + 1, 5);
    encoder e({make_encoder("big", 1, 2048)});
    e.append({"long", "d"});
    e.send("encode");
    CHECK(e.latents(1).size() == 28126);
    CHECK(equal(e.latents(2), 1, 4));
    CHECK((e.lengths() == ints{28126, 1}));
}

TEST(ratio_not_a_power_of_two) {
    encoder::add_buffers();
    fake::add_buffer("long", 441L * 38045, 5);
    encoder e({make_encoder("odd", 1, 441)});
    e.append({"long", "d"});
    e.send("encode");
    CHECK(equal(e.latents(1), 38045, 5));
    CHECK(equal(e.latents(2), 1, 4));
}

TEST(reload_uses_the_new_ratio) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a"});
    e.send("reload", {make_encoder("other", 2, 32)});
    e.append({"b"});
    e.send("encode");
    CHECK(equal(e.latents(1), 20, 1));
    CHECK(equal(e.latents(2), 20, 2));
    CHECK((e.lengths() == ints{20, 20}));
}

TEST(failed_reload_keeps_the_encoder) {
    encoder::add_buffers();
    std::ofstream(std::string(temp_file("corrupt.ts"))) << "not a model";
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a"});
    for (auto& name : {temp_file("missing"), temp_file("corrupt.ts"), symbol("ab"), make_encoder("no_params", 2, 32, false)}) {
        e.send("reload", {name});
    }
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 1));
}

TEST(append_after_dictionary) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.send_buffer_dictionary({"a", "b"});
    e.append({"d"});
    CHECK(e.pool() == "0=a 1=b 2=d");
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 1));
    CHECK(equal(e.latents(2), 10, 2));
    CHECK(equal(e.latents(3), 2, 4));
}

TEST(dictionary_replaces_the_pool) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a", "b", "c", "d"});
    e.send_buffer_dictionary({"b"});
    e.append({"d"});
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 2));
    CHECK(equal(e.latents(2), 2, 4));
}

TEST(dictionary_before_the_buffers_have_loaded) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.send_buffer_dictionary({"late", "b"});
    fake::add_buffer("late", 640, 7);
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 7));
    CHECK(equal(e.latents(2), 10, 2));
}

TEST(mistyped_message_keeps_the_pool) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a"});
    e.send("encod");
    CHECK(e.pool() == "0=a");
}

TEST(list_of_names_replaces_the_pool) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a"});
    e.send("b", {symbol("missing"), symbol("d")});
    CHECK(e.pool() == "0=b 1=d");
    CHECK((e.lengths() == ints{10, 2}));
    e.send("encode");
    CHECK(equal(e.latents(1), 10, 2));
    CHECK(equal(e.latents(2), 2, 4));
}

TEST(clear) {
    encoder::add_buffers();
    encoder e({make_encoder("small", 4, 64)});
    e.append({"a"});
    e.send("clear");
    CHECK(e.pool() == "");
    e.append({"d", "missing"});
    CHECK(e.pool() == "0=d");
}

TEST(gpu_without_an_encoder) {
    encoder e(atoms{});
    e.set("gpu", false);
    CHECK(!bool(e.object().gpu));
}

TEST(unusable_encoder_is_refused) {
    for (auto& name : {temp_file("missing.ts"), make_encoder("no_params", 2, 32, false)}) {
        encoder e(atoms{name});
        CHECK(!e.created());
    }
}

TEST(real_encoder) {
    if (!std::filesystem::exists(REAL_ENCODER)) {
        SKIP("help/percussion.ts is not here");
    }
    fake::add_buffer("audio", 48000, 0.1);
    encoder e({symbol(REAL_ENCODER)});
    e.set("gpu", false);
    e.append({"audio"});
    e.send("encode");
    CHECK(e.latents(1).size() == 24); // 48000 samples at 2048 per latent
}
