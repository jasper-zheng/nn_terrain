#pragma once

#include "../../../backend/backend.h"

#include "c74_min.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

#include "min_dictionary.h"
#include "min_path.h"
#include "utils.h"

using namespace c74::min;
using namespace c74::min::ui;

// The folder of this package, found from where Max loaded this external.
inline std::string package_folder([[maybe_unused]] const char* bundle_id) {
#ifdef WIN_VERSION
    char    pathstr[4096];
    HMODULE hm = nullptr;
    if (!GetModuleHandleExA(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)&package_folder, &hm)) {
        int ret = GetLastError();
        fprintf(stderr, "GetModuleHandle() returned %d\n", ret);
    }
    GetModuleFileNameA(hm, pathstr, sizeof(pathstr));
    // path now is the path to this external's binary, including the binary filename.
    auto filename = strrchr(pathstr, '\\');
    if (filename)
        *filename = 0;
    auto externals = strrchr(pathstr, '\\');
    if (externals)
        *externals = 0;
    path p{ pathstr };    // convert to Max path
    return p;
#endif    // WIN_VERSION

#ifdef MAC_VERSION
    CFStringRef id = CFStringCreateWithCString(nullptr, bundle_id, kCFStringEncodingUTF8);
    CFURLRef    url = CFBundleCopyExecutableURL(CFBundleGetBundleWithIdentifier(id));
    char        file[4096];
    CFURLGetFileSystemRepresentation(url, true, reinterpret_cast<UInt8*>(file), sizeof(file));
    CFRelease(url);
    CFRelease(id);
    // <package>/externals/nn.terrain~.mxo/Contents/MacOS/nn.terrain~
    string folder{ file };
    return folder.erase(folder.rfind("/externals/"));
#endif    // MAC_VERSION
}

inline std::string with_extension(const std::string &checkpoint) {
    return checkpoint.ends_with(".pt") ? checkpoint : checkpoint + ".pt";
}

// libtorch's messages go on with a stack trace.
inline std::string first_line(const std::exception &e) {
    const std::string text = e.what();
    return text.substr(0, text.find('\n'));
}

// The dictionary under a key of another. Throws if there is none.
inline min_dict sub_dictionary(min_dict &parent, const std::string &key) {
    const atom entry = parent.at(key);
    error(entry.a_type != c74::max::A_OBJ, key + " isn't a dictionary");
    return min_dict(entry);
}

// The arguments that all three objects take. This is only their documentation, setup() reads them.
struct terrain_arguments {
    object_base* owner;

    argument<int> control_dim {owner, "control_dim", "Dimensionality of the input space.", true};
    argument<int> latent_dim {owner, "latent_dim", "Dimensionality of the autoencoder's latent space.", true};
    argument<float> gauss_scale {owner, "gauss_scale", "(Optional) Gaussian scale of the neural network. A float value between 0-1 is suggested, by default is 0.1. A higher Gaussian scale leads to a noisy terrain. If the Gaussian scale is 0, the Fourier feature mapping layer will be removed, will result in a smooth (low frequency) terrain."};
    argument<int> network_channel {owner, "network_channel", "(Optional) Number of channels in the neural network's fully connected layers, by default is 128"};
    argument<int> feature_size {owner, "feature_size", "(Optional) Size of the random Fourier feature mapping, higher feature size is suggested when using high dimensional control space, by default is 256."};
    argument<int> buffer_size {owner, "buffer_size", "(Optional) Size of the internal buffer (the same as decoder's compression ratio is suggested)."};

    argument<symbol> checkpoint_path {owner, "checkpoint_path", "If only one argument is given, it should be the path to a model checkpoint."};
};

// Everything that nn.terrain~, mc.nn.terrain~ and mcs.nn.terrain~ have in common.
//
// An object runs one network for one or more voices. A voice is a control point that comes in and
// the latent vector that goes out for it. The objects differ only in how they lay voices out over
// inlets, outlets and audio channels. Each says so by overriding the functions under LAYOUT.
//
// T is the object's own class, with an `external_name` and a `bundle_id` (as in its CMakeLists.txt).
// Its constructor calls setup(). operator_type is Min's vector_operator<> or mc_operator<>.
template <class T, class operator_type>
class terrain_base : public object<T>, public operator_type {
public:
    MIN_DESCRIPTION{"Latent terrain priors for neural audio autoencoders, for generating latent vectors"};
    MIN_TAGS        { "" };
    MIN_AUTHOR{"Jasper Shuoyang Zheng"};
    MIN_RELATED        { "nn~, nn.terrain.gui, nn.terrain.encode, nn.terrain.record" };

    // The Max console
    using object<T>::cout;
    using object<T>::cwarn;
    using object<T>::cerr;

    ~terrain_base();

    // LAYOUT
    virtual void create_signal_ports() = 0;                     // calls add_inlet() and add_outlet()
    virtual int in_channel(int voice, int dimension) const = 0; // the audio channel of a control dimension, or -1 if it has none
    virtual int out_channel(int voice, int dimension) const = 0; // the audio channel of a latent dimension

    // Max's questions about multichannel cables, for objects with an mc_operator<>.
    // The second returns whether the outlets' channel counts may have changed.
    virtual long outlet_channels(long outlet) { return 1; }
    virtual bool inlet_channels_changed(long inlet, long channels) { return false; }

    // Audio channels come one inlet after another. An inlet has one until Max says otherwise.
    std::vector<int> m_inlet_channels;
    int first_channel(int inlet) const { return std::accumulate(m_inlet_channels.begin(), m_inlet_channels.begin() + inlet, 0); }

    // INLETS OUTLETS
    // Signal outlets come first, then the plot outlet and the log outlet.
    std::vector<std::unique_ptr<outlet<>>> m_outlets;
    std::vector<std::unique_ptr<inlet<>>> m_inlets;

    void add_inlet(const std::string& label, const std::string& type) { m_inlets.push_back(std::make_unique<inlet<>>(this, label, type)); }
    void add_outlet(const std::string& label, const std::string& type) { m_outlets.push_back(std::make_unique<outlet<>>(this, label, type)); }
    outlet<>& plot_outlet() { return *m_outlets[m_outlets.size()-2]; }
    outlet<>& log_outlet() { return *m_outlets[m_outlets.size()-1]; }

    // BACKEND
    std::unique_ptr<FCPPN> cppn_model;

    bool cppn_init = false;

    int m_in_dim{2}, m_out_dim{8}; // fixed, because the inlets and outlets depend on them
    int m_cmax{128}, m_mapping_size{256};
    float m_gauss_scale{0.1};

    void setup(const atoms &args);
    bool ready();
    terrain_shape open_checkpoint(string path, torch::serialize::InputArchive &archive);
    void create_model(const terrain_shape &shape, torch::serialize::InputArchive *checkpoint);

    // AUDIO PERFORM
    // Runs the network on one control point per voice every m_buffer_size samples.
    int m_voices{1};
    int m_buffer_size{2048};
    int m_in_count{0};              // samples since the last run
    std::vector<float> m_points;    // control points, [voice][control dimension]
    std::vector<double> m_held;     // the value that each output channel holds until the next run

    void set_voices(int voices);
    void operator()(audio_bundle input, audio_bundle output);
    void infer();

    // BACKGROUND THREADS
    std::atomic<bool> m_should_stop{false};
    std::unique_ptr<std::thread> m_train_thread, m_plot_thread;
    std::binary_semaphore m_should_train_lock{0}, m_should_plot_lock{0};
    std::binary_semaphore m_finish_train_lock{1}, m_finish_plot_lock{1};

    void train_loop();
    void plot_loop();

    // PLOTTING
    min_dict sampled_dict{symbol(true)};
    min_dict terrain_dict{symbol(true)};
    float x_lo_prev{0.0}, x_hi_prev{0.0}, y_lo_prev{0.0}, y_hi_prev{0.0};
    int x_res_prev{0}, y_res_prev{0}, plot_resolution_prev{0};
    void sample_interval(float x_lo, float x_hi, int x_res,
                         float y_lo, float y_hi, int y_res, int c);
    at::Tensor create_sample_tensor();

    // What to plot, for the plot thread. A lock of its own, so the main thread never waits for a plot or for training.
    std::mutex m_plot_mutex;
    at::Tensor m_plot_points; // {rows, columns, 2}
    int m_plot_channel{0};

    // TRAINING DATA
    min_dict training_data = {symbol(true)};
    min_dict coord_dict = {symbol(true)};
    min_dict latent_dict = {symbol(true)};

    void load_trajectories(min_dict &dataset, const string &key, min_dict &destination, const char *kind);

    bool dataset_updated = true;

    min_dict dataset_info_dict {symbol(true)};
    min_dict dataset_co_dict {symbol(true)};
    min_dict dataset_lt_dict {symbol(true)};
    atoms dataset_summary;

    atoms create_dataset();

    std::atomic<int> total_epochs{0};
    std::atomic<float> loss_log{0.0f};

    // ATTRIBUTES AND MESSAGES
    attribute<bool> enable_cppn {this, "enable_terrain", false, title{"Enable Terrain"},
        description{"Enable / disable cppn computation"},
        setter{ MIN_FUNCTION {
            return {cppn_init && args[0]};
        }}
    };

    message<> m_sample_interval {this, "plot_interval", "Sample the terrain across a closed interval to plot into the GUI, only 2D interval dimension is supported at the moment.   <br /><br />Args:  <br />1D [not implemented]: lo, hi, resolution;  <br />2D: values at left, top, right, bottom, x_resolution, y_resolution, latent_channel (optional, default 0)",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            if (args.size() == 3) {
                cerr << "plot_interval: 1D sampling not implemented" << endl;
                return {};
            } else if (args.size() == 6) {
                sample_interval(args[0], args[2], args[4], args[1], args[3], args[5], 0);
                return {};
            } else if (args.size() == 7) {
                sample_interval(args[0], args[2], args[4], args[1], args[3], args[5], args[6]);
                return {};
            }
            cerr << "plot_interval: wrong number of arguments" << endl;
            return {};
        }
    };

    attribute<int,threadsafe::undefined,limit::clamp> plot_resolution {this, "plot_resolution", 1, title{"Plot Resolution"}, description {"(int) stride 1~16"},range{{1, 16}}};
    attribute<bool> plot_colour {this, "plot_multi_channel", false, title{"Plot Multi-Channel"}, description {"(bool) Plot multiple latent channels at once (only support the adjacent 4 channels at the moment)"}};

    attribute<number,threadsafe::undefined,limit::clamp> lr{ this, "training_lr", 0.001, title{"Training Learning Rate"}, description{"learning rate when training the nn"}, range{{0.0001, 0.1}}, category{"Training"}};
    attribute<int,threadsafe::undefined,limit::clamp> batch_size{ this, "training_batchsize", 32, title{"Training Batch Size"}, description{"batch size when training the nn"}, range{{4, 128}}, category{"Training"}};

    attribute<int> epoch_per_cycle {this, "training_epoch", 10, title{"Training Epoch"}, description {"(int) train the model for this many epochs when one train message is received"}, category{"Training"}};

    // Min calls this once, when Max loads the external.
    message<> maxclass_setup{ this, "maxclass_setup",
        MIN_FUNCTION {
            cout << T::external_name << " version: 1.5.6.2 Jul-2026 - torch version: " << TORCH_VERSION << endl;

            if constexpr (std::is_base_of_v<mc_operator_base, operator_type>) {
                using c74::max::method;
                c74::max::t_class *c = args[0];
                c74::max::class_addmethod(c, (method)max_multichanneloutputs, "multichanneloutputs", c74::max::A_CANT, 0);
                c74::max::class_addmethod(c, (method)max_inputchanged, "inputchanged", c74::max::A_CANT, 0);
            }
            return {};
        }
    };
    static long max_multichanneloutputs(c74::max::t_object *x, long index, long count) {
        return reinterpret_cast<minwrap<T>*>(x)->m_min_object.outlet_channels(index);
    }
    static long max_inputchanged(c74::max::t_object *x, long index, long count) {
        return reinterpret_cast<minwrap<T>*>(x)->m_min_object.inlet_channels_changed(index, count);
    }

    message<> dictionary { this, "dictionary",
        "Use a dictionary to gather training data for the terrain (will replace what has been loaded before). ",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            try {
                min_dict d = {args[0]}; // throws if Max has no dictionary of this name

                c74::max::t_symbol    **keys = NULL;
                long        numkeys = 0;
                c74::max::dictionary_getkeys(d.m_instance, &numkeys, &keys);

                for (int i = 0; i < numkeys; i++){
                    const string key = keys[i]->s_name;
                    if (key == "coordinates"){
                        load_trajectories(d, key, coord_dict, "spatial");
                    } else if (key == "latents"){
                        load_trajectories(d, key, latent_dict, "latent");
                    } else if (key != "anchors"){
                        cerr << "unknown key: " << key << endl;
                    }
                }
                // freeing memory for keys
                if (keys){
                    c74::max::dictionary_freekeys(d.m_instance, numkeys, keys);
                }
            } catch (const std::exception &e) {
                cerr << e.what() << endl;
                return {};
            }
            training_data.touch();
            log_outlet().send("dataset","dictionary", training_data.name());
            return {};
        }
    };

    message<> model_summary {this, "model_summary", "Model summary",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            min_dict net_args_dict {symbol(true)};
            int64_t parameter_count = 0;
            for (const auto &weights : cppn_model->m_model->parameters()) {
                parameter_count += weights.numel();
            }

            net_args_dict["input_dimension"] = m_in_dim;
            net_args_dict["output_dimension"] = m_out_dim;
            net_args_dict["gaussian_scale"] = m_gauss_scale;
            net_args_dict["number_of_channels"] = m_cmax;
            net_args_dict["features_size"] = m_mapping_size;
            net_args_dict["number_of_parameters"] = static_cast<int>(parameter_count);

            log_outlet().send("summary", "dictionary", net_args_dict.name());
            return {};
        }
    };

    message<> dataset_summary_m {this, "dataset_summary", "Coordinates-latents pairs summary",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            try{
                if (dataset_updated){
                    dataset_summary = create_dataset();
                }
                if (dataset_summary[0] == 0){
                    cwarn << "no data loaded" << endl;
                    return {};
                }
                symbol shape_key{"shape"};
                symbol range_key{"range"};

                dataset_info_dict["dataset_len"] = static_cast<int>(dataset_summary[0]);

                atoms shape_co = {dataset_summary[3], dataset_summary[4]};
                c74::max::dictionary_appendatoms(dataset_co_dict.m_instance, shape_key, shape_co.size(), &shape_co[0]);
                atoms range_co = {dataset_summary[5], dataset_summary[6]};
                c74::max::dictionary_appendatoms(dataset_co_dict.m_instance, range_key, range_co.size(), &range_co[0]);

                atoms shape_lt = {dataset_summary[7], dataset_summary[8]};
                c74::max::dictionary_appendatoms(dataset_lt_dict.m_instance, shape_key, shape_lt.size(), &shape_lt[0]);
                atoms range_lt = {dataset_summary[9], dataset_summary[10]};
                c74::max::dictionary_appendatoms(dataset_lt_dict.m_instance, range_key, range_lt.size(), &range_lt[0]);

                dataset_info_dict.touch();
                log_outlet().send("summary", "dictionary", dataset_info_dict.name());
            } catch (const std::exception &e) {
                cerr << e.what() << endl;
            }
            return {};
        }
    };

    attribute<bool> cppn_gpu{this, "gpu", false,
        description{"Enable / disable gpu usage when available"},
        setter{ MIN_FUNCTION {
            if (cppn_init){
                cppn_model->use_gpu(bool(args[0]));
            }
            return args;
        }}
    };

    message<> new_cppn {this, "new", "Create a new terrain model.   <br /><br />Args:  <br />path (optional): path to a model checkpoint, if not given, a new model will be created;  <br />gaussian_scale: Gaussian scale of the neural network;  <br />network_channel: number of channels in the neural network's fully connected layers;  <br />feature_size: size of the random Fourier feature mapping.",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            try {
                if (args.size() == 3) {
                    create_model({m_in_dim, m_out_dim, int(args[1]), float(args[0]), int(args[2])}, nullptr);
                } else if (args.size() != 1) {
                    error("wrong number of arguments");
                } else if (args[0].a_type != c74::max::A_SYM) {
                    error("argument should be a path");
                } else {
                    torch::serialize::InputArchive archive;
                    const string path = args[0];
                    const auto shape = open_checkpoint(path, archive);
                    if (shape.in_dim != m_in_dim || shape.out_dim != m_out_dim) {
                        error(path + " has " + std::to_string(shape.in_dim) + " control and " + std::to_string(shape.out_dim)
                              + " latent dimensions, but this terrain has " + std::to_string(m_in_dim) + " and " + std::to_string(m_out_dim));
                    }
                    create_model(shape, &archive);
                }
                cout << "terrain setup finished" << endl;
            } catch (const std::exception &e) {
                cerr << "new: " << first_line(e) << endl;
            }
            return {};
        }
    };

    message<> train_cycle {this, "train", "Train the terrain model with one batch",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            if (dataset_updated){
                try{
                    dataset_summary = create_dataset();
                    if (dataset_summary[0]==0){
                        cerr << "no data loaded" << endl;
                        return {};
                    }
                } catch (const std::exception &e) {
                    cerr << e.what() << endl;
                    return {};
                }
            }
            m_should_train_lock.release();
            return {};
        }
    };

    // Sends what the background threads finished. Only the main thread may use the outlets.
    timer<timer_options::defer_delivery> m_train_timer { this,
        MIN_FUNCTION {
            if (m_finish_train_lock.try_acquire()) {
                log_outlet().send("loss", loss_log.load());
                log_outlet().send("epoch", total_epochs.load());
            }
            if (m_finish_plot_lock.try_acquire()) {
                atom count = c74::max::dictionary_getentrycount(terrain_dict.m_instance);
                if (count == 0){
                    m_train_timer.delay(100);
                    return {};
                }
                sampled_dict.touch();
                plot_outlet().send("dictionary", sampled_dict.name());
            }
            m_train_timer.delay(100);
            return {};
        }
    };

    attribute<symbol> external_path{ this, "saving_path", "none", title{"Saving Path"}, category{"Saving"}, setter{ MIN_FUNCTION{
        if (args[0] == "none") {
            return { symbol(package_folder(T::bundle_id)) };
        }
        try {
            min_path check(static_cast<string>(args[0])); // throws if there is no such folder
            return { args[0] };
        } catch (...) {
            symbol folder = package_folder(T::bundle_id);
            cwarn << "Error reading folder, set to default" << endl;
            return { folder };
        }
        } }
    };

    attribute<symbol> saving_name{ this, "saving_name", "UntitledTerrain", title{"Saving Name"}, category{"Saving"}, setter{ MIN_FUNCTION{
        std::string str = std::string(args[0]);
        str.erase(std::remove(str.begin(), str.end(), ' '), str.end()); // remove spaces
        if (str.empty()) {
            return { "UntitledTerrain" };
        } else {
            return { args[0] };
        }
        } }
    };

    message<> save_cppn {this, "checkpoint", "Checkpoint and save the terrain model",
        MIN_FUNCTION {
            if (!ready()) {
                return {};
            }
            const std::string folder = std::to_string(external_path);
            const std::string saved_name = with_extension(std::to_string(saving_name));
            try {
                cppn_model->save((std::filesystem::path(folder) / saved_name).string(), {m_in_dim, m_out_dim, m_cmax, m_gauss_scale, m_mapping_size});
                cout << saved_name << " saved to: " << folder << endl;
            } catch (const std::exception &e) {
                cerr << "error saving the model: " << first_line(e) << endl;
            }
            return {};
        }
    };
};

// SETUP

// Takes one of these. Leaves the object disabled if they are wrong.
// (checkpoint_path)
// (control_dim, latent_dim, [gauss_scale, [network_channel, [feature_size, [buffer_size]]]])
template <class T, class operator_type>
void terrain_base<T, operator_type>::setup(const atoms &args) {
    using c74::max::A_LONG, c74::max::A_FLOAT, c74::max::A_SYM;
    torch::serialize::InputArchive archive;
    terrain_shape shape{m_in_dim, m_out_dim, m_cmax, m_gauss_scale, m_mapping_size};

    if (args.empty()) {
        return;
    }
    if (args.size() == 1) {
        if (args[0].a_type != A_SYM) {
            cerr << "argument should be a path" << endl;
            return;
        }
        shape = open_checkpoint(args[0], archive);
    }
    if (args.size() >= 2) {
        if (args[0].a_type != A_LONG || args[1].a_type != A_LONG) {
            cerr << "first and second args should be integers" << endl;
            return;
        }
        if (int(args[0]) <= 0 || int(args[0]) > 6 || int(args[1]) <= 0 || int(args[1]) > 1024) {
            cerr << "control_dim should be positive integers <= 6, latent_dim should be positive integers <= 1024" << endl;
            return;
        }
        shape.in_dim = int(args[0]);
        shape.out_dim = int(args[1]);
    }
    if (args.size() >= 3) {
        if (args[2].a_type != A_FLOAT && args[2].a_type != A_LONG) {
            cerr << "third arg should be a number" << endl;
            return;
        }
        if (!(float(args[2]) >= 0 && float(args[2]) <= 10)) {
            cerr << "third arg should be between 0 and 10" << endl;
            return;
        }
        shape.gauss_scale = float(args[2]);
    }
    if (args.size() >= 4) {
        if (args[3].a_type != A_LONG) {
            cerr << "fourth arg be an integer" << endl;
            return;
        }
        if (int(args[3]) < 1 || int(args[3]) > 1024) {
            cerr << "fourth arg should be positive integers <= 1024" << endl;
            return;
        }
        shape.c_max = int(args[3]);
    }
    if (args.size() >= 5) {
        if (args[4].a_type != A_LONG) {
            cerr << "fifth arg be an integer" << endl;
            return;
        }
        if (int(args[4]) < 16 || int(args[4]) > 2048) {
            cerr << "fifth arg should be positive integers between [16, 2048]" << endl;
            return;
        }
        shape.mapping_size = int(args[4]);
    }
    if (args.size() >= 6) {
        m_buffer_size = power_ceil(int(args[5]));
    }
    if (args.size() >= 7) {
        cerr << "too many arguments" << endl;
        return;
    }

    cppn_model = std::make_unique<FCPPN>();
    create_model(shape, args.size() == 1 ? &archive : nullptr);
    m_in_dim = shape.in_dim;
    m_out_dim = shape.out_dim;
    cppn_init = true;

    create_signal_ports();
    m_inlet_channels.assign(m_inlets.size(), 1);
    add_outlet("(dictionary) plotted interval", "dictionary");
    add_outlet("(message) logging information, route option: summary, dataset, dataset_length, epoch, loss", "message");
    set_voices(m_voices);

    external_path = package_folder(T::bundle_id);

    training_data["coordinates"] = coord_dict;
    training_data["latents"] = latent_dict;

    sampled_dict["terrain"] = terrain_dict;

    dataset_info_dict["coordinates"] = dataset_co_dict;
    dataset_info_dict["latents"] = dataset_lt_dict;

    m_train_thread = std::make_unique<std::thread>([this] { train_loop(); });
    m_plot_thread = std::make_unique<std::thread>([this] { plot_loop(); });

    m_train_timer.delay(200);
}

template <class T, class operator_type>
terrain_base<T, operator_type>::~terrain_base() {
    m_should_stop = true;
    if (m_train_thread){
        m_train_thread->join();
    }
    if (m_plot_thread){
        m_plot_thread->join();
    }
    m_train_timer.stop();

    terrain_dict.clear();
    latent_dict.clear();
    coord_dict.clear();
}

// Whether setup() worked. If not, there is no network and there are no outlets, so messages must do nothing.
template <class T, class operator_type>
bool terrain_base<T, operator_type>::ready() {
    if (!cppn_init) {
        cerr << "this terrain isn't set up, check its arguments" << endl;
    }
    return cppn_init;
}

// Opens a checkpoint and returns the sizes of its network. Throws if it can't.
template <class T, class operator_type>
terrain_shape terrain_base<T, operator_type>::open_checkpoint(string path, torch::serialize::InputArchive &archive) {
    path = with_extension(path);
    try {
        archive.load_from(std::string(min_path(path)));

        auto read = [&](const char *key) {
            torch::Tensor value;
            archive.read(key, value);
            return value.item();
        };
        return {read("m_in_dim").toInt(), read("m_out_dim").toInt(), read("m_cmax").toInt(),
                read("m_gauss_scale").toFloat(), read("m_mapping_size").toInt()};
    } catch (const std::exception &e) {
        throw std::runtime_error("can't load " + path + ": " + first_line(e));
    }
}

// Swaps in a new network, with a checkpoint's weights if given. If this throws, the old network stays.
template <class T, class operator_type>
void terrain_base<T, operator_type>::create_model(const terrain_shape &shape, torch::serialize::InputArchive *checkpoint) {
    FourierCPPN model(shape.in_dim, shape.out_dim, shape.c_max, shape.gauss_scale, shape.mapping_size);
    if (checkpoint) {
        model->load(*checkpoint);
    }
    model->eval();
    model->forward(torch::ones({1, shape.in_dim}, torch::kFloat)); // throws if the network can't run
    cppn_model->set_model(model);

    m_cmax = shape.c_max;
    m_gauss_scale = shape.gauss_scale;
    m_mapping_size = shape.mapping_size;
}

// AUDIO PERFORM

// Every output channel is silent until the next run of the network.
template <class T, class operator_type>
void terrain_base<T, operator_type>::set_voices(int voices) {
    m_voices = voices;
    m_points.assign(m_voices * m_in_dim, 0.0f);
    m_held.assign(m_voices * m_out_dim, 0.0);
}

template <class T, class operator_type>
void terrain_base<T, operator_type>::operator()(audio_bundle input, audio_bundle output) {
    if (!cppn_init || !enable_cppn) {
        output.clear();
        return;
    }

    m_in_count += static_cast<int>(input.frame_count());
    if (m_in_count >= m_buffer_size) {
        m_in_count %= m_buffer_size;

        // each control point is the first sample of this signal vector
        for (int v(0); v < m_voices; v++){
            for (int d(0); d < m_in_dim; d++){
                const int channel = in_channel(v, d);
                const bool exists = channel >= 0 && channel < input.channel_count();
                m_points[v * m_in_dim + d] = exists ? static_cast<float>(*input.samples(channel)) : 0.0f;
            }
        }
        infer();
    }

    for (int c(0); c < output.channel_count(); c++) {
        std::fill_n(output.samples(c), output.frame_count(), m_held[c]);
    }
}

// Runs the network on m_points and holds the result.
template <class T, class operator_type>
void terrain_base<T, operator_type>::infer() {
    // NON-BLOCKING: never stall the audio thread. If training currently holds the
    // model, bail out and keep holding the previous latents.
    std::unique_lock<std::mutex> model_lock(cppn_model->m_model_mutex, std::try_to_lock);
    if (!model_lock.owns_lock()){
        return;
    }

    c10::InferenceMode guard; // no autograd graph is built on the audio thread

    at::Tensor latents; // {m_voices, m_out_dim}
    try {
        at::Tensor points = torch::from_blob(m_points.data(), {m_voices, m_in_dim}, torch::kFloat)
                                .to(cppn_model->m_device);
        latents = cppn_model->m_model->forward(points);
        latents = latents.clamp_min(-100.0f).clamp_max(100.0f).to(torch::kCPU).contiguous();
    } catch (const std::exception &e) {
        cout << e.what() << endl;
        return;
    }
    model_lock.unlock();

    const float *values = latents.template data_ptr<float>();
    for (int v(0); v < m_voices; v++){
        for (int d(0); d < m_out_dim; d++){
            m_held[out_channel(v, d)] = values[v * m_out_dim + d];
        }
    }
}

// TRAINING

// Replaces the coordinates or the latents with those in a dictionary, {trajectory: {dimension: values}}.
template <class T, class operator_type>
void terrain_base<T, operator_type>::load_trajectories(min_dict &dataset, const string &key, min_dict &destination, const char *kind) {
    try {
        min_dict trajectories = sub_dictionary(dataset, key);
        const int count = static_cast<int>(c74::max::dictionary_getentrycount(trajectories.m_instance));
        if (count == 0) {
            destination.clear();
        } else {
            destination = trajectories;
            cout << count << " " << kind << " trajectories loaded." << endl;
        }
        dataset_updated = true;
    } catch (const std::exception &e) {
        cerr << e.what() << endl;
    }
}

// Turns the trajectories into training data. Returns its size, shapes and ranges for dataset_summary, or {0}.
template <class T, class operator_type>
atoms terrain_base<T, operator_type>::create_dataset() {
    int coord_count = static_cast<int>(c74::max::dictionary_getentrycount(coord_dict.m_instance));
    int latent_count = static_cast<int>(c74::max::dictionary_getentrycount(latent_dict.m_instance));

    if (coord_count==0 || latent_count==0){
        cwarn << "coordinates or latents not set" << endl;
        return {{0}};
    }

    int dataset_len = 0;
    int traj_len = 0;

    if (latent_count > coord_count){
        cwarn << "latent trejectories "<<latent_count<<" > audio trejectories "<<coord_count<<", using all audio with " << latent_count - coord_count << " latent trejectories remained" << endl;
        traj_len = coord_count;
    } else if (latent_count < coord_count){
        cwarn << "audio trejectories "<<coord_count<<" > latent trejectories"<<latent_count<<", using all latent trejectories with " << coord_count - latent_count << "audio trejectories remained" << endl;
        traj_len = latent_count;
    } else {
        traj_len = latent_count;
    }

    std::vector<at::Tensor> coord_trim;
    std::vector<at::Tensor> latent_trim;

    for (int i(0); i < traj_len; i++){
        const std::string trajectory = std::to_string(i+1);
        min_dict c_seg_dict = sub_dictionary(coord_dict, trajectory);
        min_dict l_seg_dict = sub_dictionary(latent_dict, trajectory);

        int coord_dim_here = static_cast<int>(c74::max::dictionary_getentrycount(c_seg_dict.m_instance));
        int latent_dim_here = static_cast<int>(c74::max::dictionary_getentrycount(l_seg_dict.m_instance));

        if (m_out_dim != latent_dim_here){
            cerr << "latents dimension " << latent_dim_here << " doesn't match latent_dim" << endl;
            return {{0}};
        }
        if (coord_dim_here < m_in_dim){
            cerr << "coordinates dimension " << coord_dim_here << " is less than control_dim " << m_in_dim << endl;
            return {{0}};
        }

        // [dimension][point]. Only use as many points as every dimension has.
        std::vector<atoms> coords, latents;
        size_t point_count = SIZE_MAX;
        for (int k(0); k < m_in_dim; k++){
            coords.push_back(c_seg_dict.at(std::to_string(k)));
            point_count = std::min(point_count, coords.back().size());
        }
        for (int k(0); k < m_out_dim; k++){
            latents.push_back(l_seg_dict.at(std::to_string(k)));
            point_count = std::min(point_count, latents.back().size());
        }

        auto to_tensor = [&](const std::vector<atoms> &dimensions) {
            std::vector<float> values;
            for (const auto &dimension : dimensions){
                for (size_t j(0); j < point_count; j++){
                    values.push_back(static_cast<float>(dimension[j]));
                }
            }
            const auto rows = static_cast<int64_t>(dimensions.size()), columns = static_cast<int64_t>(point_count);
            return torch::from_blob(values.data(), {rows, columns}, torch::kFloat).clone();
        };
        coord_trim.push_back(to_tensor(coords));
        latent_trim.push_back(to_tensor(latents));
        dataset_len += static_cast<int>(point_count);
    }

    if (dataset_len == 0){
        cerr << "the trajectories are empty" << endl;
        return {{0}};
    }
    // {points, dimensions}
    at::Tensor training_coords = torch::cat(coord_trim, 1).permute({1,0});
    at::Tensor training_latents = torch::cat(latent_trim, 1).permute({1,0});

    std::vector<int> traj_info = {
        static_cast<int>(training_coords.size(0)),
        static_cast<int>(training_coords.size(1))
    };
    std::vector<float> traj_range_info = {
        training_coords.min().item<float>(),
        training_coords.max().item<float>()
    };
    std::vector<int> lat_info = {
        static_cast<int>(training_latents.size(0)),
        static_cast<int>(training_latents.size(1))
    };
    std::vector<float> lat_range_info = {
        training_latents.min().item<float>(),
        training_latents.max().item<float>()
    };

    log_outlet().send("dataset_length", static_cast<float>(dataset_len));
    cppn_model->set_dataset(training_coords, training_latents);
    dataset_updated = false;

    return {{
        dataset_len,
        coord_count,
        latent_count,
        traj_info[0], // trajs.size(0)
        traj_info[1], // trajs.size(1)
        traj_range_info[0], // traj_range_info.min()
        traj_range_info[1], // traj_range_info.max()
        lat_info[0],  // latents.size(0)
        lat_info[1],  // latents.size(1)
        lat_range_info[0],  // lat_range_info.min()
        lat_range_info[1]   // lat_range_info.max()
    }};
}

template <class T, class operator_type>
void terrain_base<T, operator_type>::train_loop() {
    while (!m_should_stop) {
        if (m_should_train_lock.try_acquire_for(std::chrono::milliseconds(100))) {
            try {
                loss_log = cppn_model->train_for(epoch_per_cycle, batch_size, lr);
                total_epochs += epoch_per_cycle;
                m_finish_train_lock.release();
            } catch (const std::exception &e) {
                cerr << e.what() << endl;
            }
        }
    }
}

// PLOTTING

template <class T, class operator_type>
void terrain_base<T, operator_type>::plot_loop() {
    while (!m_should_stop) {
        if (m_should_plot_lock.try_acquire_for(std::chrono::milliseconds(100))) {
            while (m_should_plot_lock.try_acquire()) {} // only draw the latest of the requests so far
            std::unique_lock<std::mutex> plot_lock(m_plot_mutex);
            at::Tensor points = m_plot_points;
            const int c = m_plot_channel;
            plot_lock.unlock();

            terrain_dict.clear();
            std::unique_lock<std::mutex> model_lock(cppn_model->m_model_mutex);
            c10::InferenceMode guard; // plotting only needs forward; skip autograd
            bool multi_channel = plot_colour && c + 4 <= m_out_dim;

            // one latent channel of a row of points
            auto append_channel = [](min_dict &to, int key, const at::Tensor &latents, int channel) {
                at::Tensor values = latents.index({torch::indexing::Slice(), channel}).to(torch::kCPU).contiguous();
                atoms result(values.data_ptr<float>(), values.data_ptr<float>() + values.numel());
                c74::max::dictionary_appendatoms(to.m_instance, symbol(key), result.size(), &result[0]);
            };
            try {
                points = points.to(cppn_model->m_device);
                for (int i(0); i < points.size(0); i++){ // y
                    at::Tensor tensor_in = points.index({i});
                    at::Tensor tensor_out = cppn_model->m_model->forward(tensor_in).to(torch::kFloat);
                    if (multi_channel){
                        min_dict row_dict = {};
                        for (int j(0); j < 4; j++){
                            append_channel(row_dict, j, tensor_out, c+j);
                        }
                        terrain_dict[std::to_string(i)] = row_dict;
                    } else {
                        append_channel(terrain_dict, i, tensor_out, c);
                    }
                }
                m_finish_plot_lock.release();
            } catch (const std::exception &e) {
                cerr << e.what() << endl;
            }
            model_lock.unlock();
        }
    }
}

template <class T, class operator_type>
void terrain_base<T, operator_type>::sample_interval(float x_lo, float x_hi, int x_res, float y_lo, float y_hi, int y_res, int c) {
    if (x_lo == x_lo_prev && x_hi == x_hi_prev && y_lo == y_lo_prev && y_hi == y_hi_prev && y_res == y_res_prev && x_res == x_res_prev && plot_resolution == plot_resolution_prev){
        // do nothing
    } else {
        x_lo_prev = x_lo;
        x_hi_prev = x_hi;
        y_lo_prev = y_lo;
        y_hi_prev = y_hi;
        x_res_prev = x_res;
        y_res_prev = y_res;
        plot_resolution_prev = plot_resolution;
        at::Tensor points = create_sample_tensor();
        std::unique_lock<std::mutex> plot_lock(m_plot_mutex);
        m_plot_points = points;
    }
    if (c < 0 || c >= m_out_dim){
        cerr << "latent channel out of range" << endl;
        return;
    }
    if (!m_plot_points.defined() || m_plot_points.numel() == 0){
        return;
    }
    std::unique_lock<std::mutex> plot_lock(m_plot_mutex);
    m_plot_channel = c;
    plot_lock.unlock();
    m_should_plot_lock.release();
}

// The points of the current interval, or an undefined tensor if its size makes no sense.
template <class T, class operator_type>
at::Tensor terrain_base<T, operator_type>::create_sample_tensor() {
    vector<float> tensor_in_data;

    float x_stride = (x_hi_prev-x_lo_prev)/x_res_prev;
    float y_stride = (y_hi_prev-y_lo_prev)/y_res_prev;

    for (int i(0); i < y_res_prev; i+=plot_resolution){
        for (int j(0); j < x_res_prev; j+=plot_resolution){
            tensor_in_data.push_back(x_lo_prev + j * x_stride);
            tensor_in_data.push_back(y_lo_prev + i * y_stride);
        }
    }
    int canvas_width = static_cast<int>(std::ceil(x_res_prev / static_cast<float>(plot_resolution)));
    int canvas_height = static_cast<int>(std::ceil(y_res_prev / static_cast<float>(plot_resolution)));
    int canvas_size = canvas_width * canvas_height * 2;

    if (tensor_in_data.size() != canvas_size){
        cerr << "tensor_in_data size mismatch: " << tensor_in_data.size() << ", " << canvas_size << endl;
        return {};
    }
    return torch::from_blob(tensor_in_data.data(), {canvas_height, canvas_width, 2}, torch::kFloat).clone();
}
