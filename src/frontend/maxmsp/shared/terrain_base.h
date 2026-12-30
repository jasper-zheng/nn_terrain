#pragma once

#include "../../../backend/backend.h"

#include "c74_min.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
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
    virtual int in_channel(int voice, int dimension) const = 0; // the audio channel of a control dimension
    virtual int out_channel(int voice, int dimension) const = 0; // the audio channel of a latent dimension

    // Max's questions about multichannel cables, for objects with an mc_operator<>.
    // The second returns whether the outlets' channel counts may have changed.
    virtual long outlet_channels(long outlet) { return 1; }
    virtual bool inlet_channels_changed(long inlet, long channels) { return false; }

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

    int m_in_dim{2}, m_out_dim{8}, m_cmax{128}, m_mapping_size{256};
    float m_gauss_scale{0.1};

    void setup(const atoms &args);
    bool load_param_from_file(string model_path, torch::serialize::InputArchive &archive);
    bool create_model(torch::serialize::InputArchive *checkpoint);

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
    bool m_should_stop{false};
    std::unique_ptr<std::thread> m_train_thread, m_plot_thread;
    std::binary_semaphore m_should_train_lock{0}, m_should_plot_lock{0};
    std::binary_semaphore m_finish_train_lock{1}, m_finish_plot_lock{1};

    void train_loop();
    void plot_loop();

    // PLOTTING
    min_dict sampled_dict{symbol(true)};
    min_dict terrain_dict{symbol(true)};
    float x_lo_prev{0.0}, x_hi_prev{0.0}, y_lo_prev{0.0}, y_hi_prev{0.0};
    int x_res_prev{0}, y_res_prev{0}, plot_resolution_prev{0}, c_prev{0};
    void sample_interval(float x_lo, float x_hi, int x_res,
                         float y_lo, float y_hi, int y_res, int c);
    void create_sample_tensor();

    // TRAINING DATA
    at::Tensor training_coords;
    at::Tensor training_latents;

    min_dict training_data = {symbol(true)};
    min_dict coord_dict = {symbol(true)};
    min_dict latent_dict = {symbol(true)};
    int coord_len = 0;
    int latent_len = 0;

    bool dataset_updated = true;

    min_dict dataset_info_dict {symbol(true)};
    min_dict dataset_co_dict {symbol(true)};
    min_dict dataset_lt_dict {symbol(true)};
    atoms dataset_summary;

    atoms create_dataloader();

    int total_epochs = 0;
    float loss_log = 0.0f;

    // ATTRIBUTES AND MESSAGES
    attribute<bool> enable_cppn {this, "enable_terrain", false, title{"Enable Terrain"},
        description{"Enable / disable cppn computation"},
        setter{ MIN_FUNCTION {
            return {cppn_init && args[0]};
        }}
    };

    message<> m_sample_interval {this, "plot_interval", "Sample the terrain across a closed interval to plot into the GUI, only 2D interval dimension is supported at the moment.   <br /><br />Args:  <br />1D [not implemented]: lo, hi, resolution;  <br />2D: values at left, top, right, bottom, x_resolution, y_resolution, latent_channel (optional, default 0)",
        MIN_FUNCTION {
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
            c74::max::t_symbol    **keys = NULL;
            long        numkeys = 0;

            min_dict d = {args[0]};
            c74::max::dictionary_getkeys(d.m_instance, &numkeys, &keys);

            for (int i = 0; i < numkeys; i++){
                string key_str = std::string(keys[i]->s_name);
                atom d_data = d[key_str];
                min_dict d_data_dict = {d_data};
                atom count = c74::max::dictionary_getentrycount(d_data_dict.m_instance);

                if (key_str == "coordinates"){
                    coord_len = count;
                    if (coord_len == 0) {
                        coord_dict.clear();
                    } else {
                        coord_dict = d_data_dict;
                        cout << coord_len << " spatial trajectories loaded." << endl;
                    }
                    dataset_updated = true;
                } else if (key_str == "latents"){
                    latent_len = count;
                    if (latent_len==0){
                        latent_dict.clear();
                    } else {
                        latent_dict = d_data_dict;
                        cout << latent_len << " latent trajectories loaded." << endl;
                    }
                    dataset_updated = true;
                } else if (key_str == "anchors"){

                } else {
                    cerr << "unknown key, or some dictionaries are empty: " << key_str << endl;
                }
            }
            // freeing memory for keys
            if (keys){
                c74::max::dictionary_freekeys(d.m_instance, numkeys, keys);
            }
            training_data.touch();
            log_outlet().send("dataset","dictionary", training_data.name());
            return {};
        }
    };

    message<> model_summary {this, "model_summary", "Model summary",
        MIN_FUNCTION {
            min_dict net_args_dict {symbol(true)};

            net_args_dict["input_dimension"] = m_in_dim;
            net_args_dict["output_dimension"] = m_out_dim;
            net_args_dict["gaussian_scale"] = m_gauss_scale;
            net_args_dict["number_of_channels"] = m_cmax;
            net_args_dict["features_size"] = m_mapping_size;
            net_args_dict["number_of_parameters"] = static_cast<int>(cppn_model->m_model->parameters().size());

            log_outlet().send("summary", "dictionary", net_args_dict.name());
            return {};
        }
    };

    message<> dataset_summary_m {this, "dataset_summary", "Coordinates-latents pairs summary",
        MIN_FUNCTION {
            try{
                if (dataset_updated){
                    dataset_summary = create_dataloader();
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
            if (cppn_init && cppn_model->is_loaded()){
                cppn_model->use_gpu(bool(args[0]));
                cppn_model->init_optimizer(static_cast<float>(lr));
            }
            return args;
        }}
    };

    message<> new_cppn {this, "new", "Create a new terrain model.   <br /><br />Args:  <br />path (optional): path to a model checkpoint, if not given, a new model will be created;  <br />gaussian_scale: Gaussian scale of the neural network;  <br />network_channel: number of channels in the neural network's fully connected layers;  <br />feature_size: size of the random Fourier feature mapping.",
        MIN_FUNCTION {
            torch::serialize::InputArchive archive;

            if (args.size() != 3 && args.size() != 1) {
                cerr << "wrong number of argments" << endl;
                return {};
            }
            if (args.size() == 1) {
                if (args[0].a_type != c74::max::A_SYM) {
                    cerr << "argument should be a path" << endl;
                    return {};
                }
                std::string model_path = std::string(args[0]);
                if (!load_param_from_file(model_path, archive)) {
                    cerr << "error loading model from file: " << model_path << endl;
                    return {};
                }
            } else {
                m_gauss_scale = float(args[0]);
                m_cmax = int(args[1]);
                m_mapping_size = int(args[2]);
            }
            if (create_model(args.size() == 1 ? &archive : nullptr)) {
                cout << "terrain setup finished" << endl;
            }
            return {};
        }
    };

    message<> train_cycle {this, "train", "Train the terrain model with one batch",
        MIN_FUNCTION {
            if (!cppn_model->optimizer_init){
                cerr << "optimizer not initialized" << endl;
                return {};
            }
            if (dataset_updated){
                try{
                    dataset_summary = create_dataloader();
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
                log_outlet().send("loss", loss_log);
                log_outlet().send("epoch", total_epochs);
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
            if (!cppn_init){
                return {};
            }
            std::string saved_name = std::to_string(saving_name);
            if (saved_name.substr(saved_name.length() - 3) != ".pt"){
                saved_name = saved_name + ".pt";
            }
            try {
                if(cppn_model->save(std::to_string(external_path), saved_name, m_in_dim, m_out_dim, m_cmax, m_gauss_scale, m_mapping_size)){
                    cout << saved_name << " saved to: " << std::to_string(external_path) << endl;
                }
            } catch (const std::exception &e) {
                cerr << "error saving the model:" << e.what() << endl;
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

    if (args.empty()) {
        return;
    }
    if (args.size() == 1) {
        if (args[0].a_type != A_SYM) {
            cerr << "argument should be a path" << endl;
            return;
        }
        std::string model_path = std::string(args[0]);
        if (!load_param_from_file(model_path, archive)) {
            cerr << "error loading model from file: " << model_path << endl;
            return;
        }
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
        m_in_dim = int(args[0]);
        m_out_dim = int(args[1]);
    }
    if (args.size() >= 3) {
        if (args[2].a_type != A_FLOAT) {
            cerr << "third arg should be a float" << endl;
            return;
        }
        if (!(float(args[2]) >= 0 && float(args[2]) <= 10)) {
            cerr << "third arg should be non-negative float <= 10" << endl;
            return;
        }
        m_gauss_scale = float(args[2]);
    }
    if (args.size() >= 4) {
        if (args[3].a_type != A_LONG) {
            cerr << "fourth arg be an integer" << endl;
            return;
        }
        if (int(args[3]) > 1024) {
            cerr << "fourth arg should be positive integers <= 1024" << endl;
            return;
        }
        m_cmax = int(args[3]);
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
        m_mapping_size = int(args[4]);
    }
    if (args.size() >= 6) {
        m_buffer_size = power_ceil(int(args[5]));
    }
    if (args.size() >= 7) {
        cerr << "too many arguments" << endl;
        return;
    }

    if (!create_model(args.size() == 1 ? &archive : nullptr)) {
        return;
    }
    cppn_init = true;

    create_signal_ports();
    add_outlet("(dictionary) plotted interval", "dictionary");
    add_outlet("(message) logging information, route option: summary, dataset, dataset_length, epoch, loss", "message");
    set_voices(m_voices);

    external_path = package_folder(T::bundle_id);

    create_sample_tensor();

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
    terrain_dict.clear();
    latent_dict.clear();
    coord_dict.clear();

    m_should_stop = true;
    if (m_train_thread){
        m_train_thread->join();
    }
    if (m_plot_thread){
        m_plot_thread->join();
    }
    m_train_timer.stop();
}

// Opens a checkpoint and takes the network's dimensions from it.
template <class T, class operator_type>
bool terrain_base<T, operator_type>::load_param_from_file(string model_path, torch::serialize::InputArchive &archive) {
    if (model_path.substr(model_path.length() - 3) != ".pt")
        model_path = model_path + ".pt";
    min_path m_path = min_path(model_path);

    try {
        // Load the archive from the specified file path
        archive.load_from(std::string(m_path));

        // Load initialization arguments
        torch::Tensor in_dim_tensor, out_dim_tensor, c_max_tensor, gauss_scale_tensor, mapping_size_tensor;
        archive.read("m_in_dim", in_dim_tensor);
        archive.read("m_out_dim", out_dim_tensor);
        archive.read("m_cmax", c_max_tensor);
        archive.read("m_gauss_scale", gauss_scale_tensor);
        archive.read("m_mapping_size", mapping_size_tensor);

        m_in_dim = in_dim_tensor.item<int>();
        m_out_dim = out_dim_tensor.item<int>();
        m_cmax = c_max_tensor.item<int>();
        m_gauss_scale = gauss_scale_tensor.item<float>();
        m_mapping_size = mapping_size_tensor.item<int>();
    } catch (const std::exception& e) {
        cerr << "Error loading from checkpoint: " << e.what() << endl;
        return false;
    }
    return true;
}

// Replaces the network with a new one of the current dimensions, with a checkpoint's weights if given.
template <class T, class operator_type>
bool terrain_base<T, operator_type>::create_model(torch::serialize::InputArchive *checkpoint) {
    cppn_model.reset();
    cppn_model = std::make_unique<FCPPN>();

    if (!cppn_model->create(m_in_dim, m_out_dim, m_cmax, m_gauss_scale, m_mapping_size)) {
        cerr << "error during creating model" << endl;
        error();
        return false;
    }

    if (checkpoint) {
        try{
            cppn_model->m_model->load(*checkpoint);
        } catch (const std::exception& e) {
            cerr << "Error loading weights: " << e.what() << endl;
            return false;
        }
    }

    cppn_model->m_model->eval();
    cppn_model->m_model->forward(torch::ones({1, m_in_dim}, torch::kFloat)); // throws if the network can't run

    cppn_model->init_optimizer(static_cast<float>(lr));
    return true;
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
                m_points[v * m_in_dim + d] = static_cast<float>(*input.samples(in_channel(v, d)));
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

template <class T, class operator_type>
atoms terrain_base<T, operator_type>::create_dataloader() {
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

        std::vector<float> coords;
        std::vector<float> latents;

        int point_count = 0;
        atom c_data = coord_dict[std::to_string(i+1)];
        min_dict c_seg_dict = {c_data};
        atoms seg_c_atoms_tp = c_seg_dict["0"];

        atom l_data = latent_dict[std::to_string(i+1)];
        min_dict l_seg_dict = {l_data};
        atoms seg_l_atoms_tp = l_seg_dict["0"];

        point_count = seg_c_atoms_tp.size() > seg_l_atoms_tp.size() ? seg_l_atoms_tp.size() : seg_c_atoms_tp.size();

        int latent_dim_here = static_cast<int>(c74::max::dictionary_getentrycount(l_seg_dict.m_instance));

        if (m_out_dim != latent_dim_here){
            cerr << "latents dimension " << latent_dim_here << " doesn't match latent_dim" << endl;
            return {{0}};
        }
        for (int k(0); k < m_in_dim; k++){
            atoms seg_c_atoms;
            try {
                seg_c_atoms = c_seg_dict[std::to_string(k)];
            } catch (const std::exception &e) {
                cerr << "error getting coordinates from dictionary: " << e.what() << endl;
                return {{0}};
            }
            for (int j(0); j < point_count; j++){
                coords.push_back(static_cast<float>(seg_c_atoms[j]));
            }
        }
        for (int k(0); k < m_out_dim; k++){
            atoms seg_l_atoms;
            try {
                seg_l_atoms = l_seg_dict[std::to_string(k)];
            } catch (const std::exception &e) {
                cerr << "error getting latents from dictionary: " << e.what() << endl;
                return {{0}};
            }
            for (int j(0); j < point_count; j++){
                latents.push_back(static_cast<float>(seg_l_atoms[j]));
            }
        }
        coord_trim.push_back(torch::from_blob(coords.data(), {m_in_dim, point_count}, torch::kFloat).clone());
        latent_trim.push_back(torch::from_blob(latents.data(), {m_out_dim, point_count}, torch::kFloat).clone());
        dataset_len += point_count;
    }

    if (coord_trim.size() == 0 || latent_trim.size() == 0){
        cerr << "error converting to tensor" << endl;
        return {{0}};
    }
    training_coords = torch::cat(coord_trim, 1).permute({1,0});
    training_latents = torch::cat(latent_trim, 1).permute({1,0});

    std::vector<int> traj_info = {
        static_cast<int>(training_coords.size(0)),
        static_cast<int>(training_coords.size(1))
    };
    std::vector<float> traj_range_info = {
        training_coords.min().template item<float>(),
        training_coords.max().template item<float>()
    };
    std::vector<int> lat_info = {
        static_cast<int>(training_latents.size(0)),
        static_cast<int>(training_latents.size(1))
    };
    std::vector<float> lat_range_info = {
        training_latents.min().template item<float>(),
        training_latents.max().template item<float>()
    };

    auto dataset = LatentDataset(training_coords, training_latents).map(torch::data::transforms::Stack<>());
    log_outlet().send("dataset_length", static_cast<float>(dataset.size().value()));
    cppn_model->data_loader = torch::data::make_data_loader(std::move(dataset),
                                                            torch::data::DataLoaderOptions().batch_size(batch_size).drop_last(false));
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
                loss_log = cppn_model->train_for(epoch_per_cycle);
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
            terrain_dict.clear();
            std::unique_lock<std::mutex> model_lock(cppn_model->m_model_mutex);
            c10::InferenceMode guard; // plotting only needs forward; skip autograd
            int c = c_prev;
            bool multi_channel = c + 4 < m_out_dim ? plot_colour : false;
            try {
                if (multi_channel){
                    for (int i(0); i < cppn_model->sample_tensor.size(0); i++){ // y
                        min_dict row_dict = {};
                        at::Tensor tensor_in = cppn_model->sample_tensor.index({i});
                        at::Tensor tensor_out = cppn_model->m_model->forward(tensor_in).to(torch::kFloat);

                        for (int j(0); j < 4; j++){

                            at::Tensor a_out = tensor_out.index({torch::indexing::Slice(), c+j}).to(torch::kCPU);

                            auto ten_out_ptr = a_out.contiguous().data_ptr<float>();
                            atoms result(ten_out_ptr, ten_out_ptr + cppn_model->sample_tensor.size(1));

                            symbol skey{j};
                            c74::max::dictionary_appendatoms(row_dict.m_instance, skey, result.size(), &result[0]);
                        }
                        terrain_dict[std::to_string(i)] = row_dict;
                    }
                } else {
                    for (int i(0); i < cppn_model->sample_tensor.size(0); i++){ // y
                        at::Tensor tensor_in = cppn_model->sample_tensor.index({i});
                        at::Tensor tensor_out = cppn_model->m_model->forward(tensor_in).to(torch::kFloat);
                        tensor_out = tensor_out.index({torch::indexing::Slice(), c}).to(torch::kCPU);
                        auto ten_out_ptr = tensor_out.contiguous().data_ptr<float>();
                        atoms result(ten_out_ptr, ten_out_ptr + cppn_model->sample_tensor.size(1));

                        symbol skey{i};
                        c74::max::dictionary_appendatoms(terrain_dict.m_instance, skey, result.size(), &result[0]);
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
        create_sample_tensor();
    }
    if (c < 0 || c >= m_out_dim){
        cerr << "latent channel out of range" << endl;
        return;
    }
    c_prev = c;
    if (cppn_model->sample_tensor.numel() == 0){
        return;
    }
    m_should_plot_lock.release();
}

template <class T, class operator_type>
void terrain_base<T, operator_type>::create_sample_tensor() {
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
        return;
    }
    cppn_model->sample_tensor = torch::from_blob(tensor_in_data.data(), {canvas_height, canvas_width, 2}, torch::kFloat).clone().to(cppn_model->m_device);
}
