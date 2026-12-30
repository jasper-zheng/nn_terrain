#include "../../../backend/backend.h"
#include "c74_min.h"

#include <optional>
#include <string>
#include <vector>

#include "../shared/min_dictionary.h"

#include <math.h>

using namespace c74::min;
using namespace c74::min::ui;

struct pooled_buffer {
    std::string name;
    std::unique_ptr<buffer_reference> reference;
    size_t frames; // length when it was added
};

class nn_terrain : public object<nn_terrain>{
    
public:
    MIN_DESCRIPTION{"Encoding audio buffers to latent vectors with neural audio autoencoder"};
    MIN_AUTHOR{"Jasper Shuoyang Zheng"};
    MIN_RELATED        { "nn.terrain~, nn.terrain.record, nn~, nn.terrain.gui" };

    inlet<>    append_inlet      { this, "(append) Append buffers to the buffer pool", "message"};
    
    outlet<>    log_output          { this, "(dictionary) List of buffers in the pool", "dictionary"};
    outlet<>    latent_len_output   { this, "(list) Number of latents along each trajectory", "list"};

    outlet<>    dataset_output      { this, "(dictionary) Latent vectors encoded from buffers, to be sent to nn.terrain", "dictionary"};

    nn_terrain(const atoms &args = {});
    ~nn_terrain();
    
    std::vector<pooled_buffer> buffers;
    
    std::unique_ptr<Backend> m_model;
    
    std::string e_method{"encode"};
    
    int m_in_dim{1}, m_in_ratio{1}, m_out_dim{8}, m_out_ratio{2048};

    // Switches to the encoder at path_str. Throws and keeps the current encoder if it can't be loaded.
    void load_encoder(string path_str);
    
    argument<symbol> path_arg{this, "model_path", "Path to the pretrained model (encoder).", true};
    
    
  // ENABLE / DISABLE ATTRIBUTE
    attribute<bool> gpu{this, "gpu", true,
        description{"Enable / disable gpu usage when available"},
        setter{
            [this](const c74::min::atoms &args, const int inlet) -> c74::min::atoms {
                if (m_model && m_model->is_loaded())
                    m_model->use_gpu(bool(args[0]));
                // TODO: t_model->use_gpu(bool(args[0]));
                return args;
            }
        }
    };
    // TODO: add this:
//    attribute<atoms> buffer_list_attr {this, "buffer_list", "",
//        description{""},
//        setter{
//            [this](const c74::min::atoms &args, const int inlet) -> c74::min::atoms {
//                return args;
//            }
//        }
//    };

    message<> bang { this, "bang", "Post the encoded latents.",
        MIN_FUNCTION {
            dataset_output.send("dictionary", training_data.name());
            return {};
        }
    };


    attribute<int,threadsafe::undefined,limit::clamp> batch_size{ this, "encoder_batch_size", 16, description{"batch size used when encoding audio buffers"}, range{{8, 256}} };
    
  // BOOT STAMP
  message<> maxclass_setup{
      this, "maxclass_setup",
      [this](const c74::min::atoms &args, const int inlet) -> c74::min::atoms {
        cout << "torch version: " << TORCH_VERSION << endl;
        return {};
      }};
    
    min_dict training_data = {symbol(true)};
    min_dict buffer_dict = {symbol(true)};
    min_dict latent_dict = {symbol(true)};

    // Number of latents needed to cover `frames` samples of audio.
    int latent_count(size_t frames) {
        return static_cast<int>((frames + m_out_ratio - 1) / m_out_ratio);
    }

    // A buffer that doesn't exist yet has 0 frames.
    pooled_buffer reference_buffer(const std::string& name) {
        auto reference = std::make_unique<buffer_reference>(this);
        reference->set(name);
        buffer_lock<false> b {*reference};
        size_t frames = b.valid() ? b.frame_count() : 0;
        return {name, std::move(reference), frames};
    }

    std::optional<pooled_buffer> open_buffer(const std::string& name) {
        auto buffer = reference_buffer(name);
        if (!buffer_lock<false>{*buffer.reference}.valid()){
            cerr << "buffer " << name << " is not valid" << endl;
            return {};
        }
        return buffer;
    }

    void update_buffer_dict() {
        buffer_dict.clear();
        for (int i = 0; i < buffers.size(); i++){
            buffer_dict[i] = buffers[i].name;
        }
        buffer_dict.touch();
    }

    void send_latent_lengths() {
        atoms lengths;
        for (const auto& buffer : buffers){
            lengths.push_back(latent_count(buffer.frames));
        }
        latent_len_output.send(lengths);
    }

    message<> m_append_bufferlist {this, "append", "Add a buffer to the buffer pool",
        MIN_FUNCTION {
            if (args.size() != 1){
                cerr << "args size " << args.size() << " error, args size should be 1" << endl;
                return {};
            }
            auto buffer = open_buffer(args[0]);
            if (!buffer){
                return {};
            }
            buffers.push_back(std::move(*buffer));
            update_buffer_dict();
            log_output.send("dictionary", buffer_dict.name());
            send_latent_lengths();
            return {};
        }
    };
    
    message<> m_set_bufferlist {this, "anything", "Use a list of buffer names to set buffers in the buffer pool (it will overwrite previous buffers)",
        MIN_FUNCTION {
            std::vector<pooled_buffer> named;
            for (const auto& name : args){
                if (auto buffer = open_buffer(name)){
                    named.push_back(std::move(*buffer));
                }
            }
            // A mistyped message arrives here too, and must not empty the pool.
            if (named.empty()){
                cerr << "no buffers found, the buffer pool is unchanged" << endl;
                return {};
            }
            buffers = std::move(named);
            update_buffer_dict();
            log_output.send("dictionary", buffer_dict.name());
            send_latent_lengths();
            return {};
        }
    };
    
    message<> dictionary { this, "dictionary",
        "A dictionary of buffer names, key name should be 'buffers'",
        MIN_FUNCTION {
            c74::max::t_symbol    **keys = NULL;
            long        numkeys = 0;
            
            min_dict d = {args[0]};
            c74::max::dictionary_getkeys(d.m_instance, &numkeys, &keys);
            
            for (int i = 0; i < numkeys; i++){
                string key_str = std::string(keys[i]->s_name);
                atom d_data = d[key_str];
                min_dict d_data_dict = {d_data};
                if (key_str == "coordinates"){
                    cout << "please send coordinates directly to nn.terrain" << endl;
                } else if (key_str == "buffers"){
                    min_dict names = {};
                    names.copyunique(d_data_dict);
                    buffers.clear();
                    int name_count = static_cast<int>(c74::max::dictionary_getentrycount(names.m_instance));
                    for (int n = 1; n <= name_count; n++){
                        // may be sent before the buffers have loaded, so encode checks them
                        buffers.push_back(reference_buffer(atom(names[n])));
                    }
                    update_buffer_dict();
                } else {
                    cerr << "unknown key: " << key_str << endl;
                }
            }
            if (keys){
                c74::max::dictionary_freekeys(d.m_instance, numkeys, keys);
            }
            send_latent_lengths();
            return {};
        }
    };

    message<> create_dataset_from_buffers {this, "encode", "Encode buffers in the pool to a sequence of latent vectors",
        MIN_FUNCTION {
            
            if (!m_model->is_loaded()){
                cerr << "encoder not loaded" << endl;
                return {};
            }
            if (buffers.empty()){
                cerr << "no buffers loaded" << endl;
                return {};
            }
            std::vector<at::Tensor> tensor_in;
            std::vector<int> latent_lens;
            int valid_buffers = 0;
            try{
                // TODO: need a better way to convert buffers to tensors
                for (int i(0); i < buffers.size(); i++) {
                    buffer_lock<false> b {*buffers[i].reference};
                    if (!b.valid()){
                        cerr << "buffer " << i << " is not valid" << endl;
                        continue;
                    }
                    if (b.frame_count() == 0){
                        cerr << "buffer " << i << " is empty" << endl;
                        continue;
                    }
                    if (b.channel_count() < m_in_dim){
                        cerr << "buffer " << i << " has less channels than model input dimension, skipping" << endl;
                        continue;
                    }
                    vector<float> buffer_data;
                    for (int c(0); c < m_in_dim; c++){
                        for (int j(0); j < b.frame_count(); j++){
                            float buffer_data_p = b.lookup(j, c);
                            buffer_data.push_back(buffer_data_p);
                        }
                    }
                    
                    at::Tensor buffer_tensor = torch::from_blob(buffer_data.data(), {1, m_in_dim, static_cast<long long>(b.frame_count())}, torch::kFloat);
                    buffer_tensor = buffer_tensor.clone();
                    
                    // pad with zeros up to a whole number of latents
                    int latents = latent_count(b.frame_count());
                    int64_t zeros = static_cast<int64_t>(latents) * m_out_ratio - b.frame_count();
                    latent_lens.push_back(latents);
                    at::Tensor zero_fill = torch::zeros({1,m_in_dim,zeros});
                    buffer_tensor = torch::cat({buffer_tensor, zero_fill}, 2);
                    tensor_in.push_back(buffer_tensor);
                    valid_buffers+= 1;
                }
            } catch (const std::exception &e) {
                cerr << e.what() << endl;
                return {};
            }
            if (valid_buffers == 0){
                cerr << "no valid buffers found" << endl;
                return {};
            }
            auto cat_tensor_in = torch::cat(tensor_in, 2); // -> [1, 2, num_samples]
            
            std::vector<at::Tensor> tensor_out_trim;
            at::Tensor cat_tensor_out;
            std::unique_lock<std::mutex> model_lock(m_model->m_model_mutex);
            try {
                torch::NoGradGuard no_grad;
                // encode in chunks, in case the buffers are too long
                const int64_t total = cat_tensor_in.size(2);
                const int64_t chunk_size = static_cast<int64_t>(m_out_ratio) * batch_size;
                for (int64_t start = 0; start < total; start += chunk_size){
                    at::Tensor input_tensor = cat_tensor_in.slice(2, start, std::min(start + chunk_size, total)).to(m_model->m_device);
                    std::vector<torch::jit::IValue> inputs = {input_tensor};
                    
                    at::Tensor tensor_out = m_model->m_model.get_method(e_method)(inputs).toTensor();
                    
                    tensor_out = tensor_out.index({0}).permute({1,0}).to(torch::kCPU);
                    tensor_out_trim.push_back(tensor_out);
                }
                cat_tensor_out = torch::cat(tensor_out_trim, 0);
                
                model_lock.unlock();
            } catch (const std::exception &e) {
                std::string str = e.what();
                int batches = std::ceil(str.size()/1000.0);
                for (int i(0); i < batches; i++){
                    if (str.size() > 1000) {
                        std::string display = str.substr(0, 1000);
                        str.erase(0, 1000);
                        cerr << display << endl;
                    } else {
                        cerr << str << endl;
                    }
                }
                cerr << "It's likely that encoder_batch_size is too large, please try changing to a smaller buffer size" << endl;
                return {};
            }
            
            
            latent_dict.clear();
            
            torch::Tensor cat_tensor_out_clone = cat_tensor_out.permute({1,0}).contiguous();
            const float* latents_ptr = cat_tensor_out_clone.data_ptr<float>();
            
            int c = 0;
            for (int i(0); i < latent_lens.size(); i++){
                min_dict traj_dict = {};
                
                for (int z(0); z < cat_tensor_out.size(1); z++){ // latent_dim
                    atoms result(latents_ptr + c + z*cat_tensor_out.size(0), latents_ptr + c + z*cat_tensor_out.size(0)+ latent_lens[i]);
                    symbol skey{z};
                    c74::max::dictionary_appendatoms(traj_dict.m_instance, skey, result.size(), &result[0]);
                }
                c += latent_lens[i];
                latent_dict[std::to_string(i+1)] = traj_dict;
            }
            
            training_data.touch();
            dataset_output.send("dictionary", training_data.name());
            return {};
        }
    };

    message<> clear_buffers {this, "clear", "Clear recorded latents",
        MIN_FUNCTION {
            buffers.clear();
            update_buffer_dict();
            
            log_output.send("dictionary", buffer_dict.name());
            return {};
        }
    };
    
    message<> reload_m {this, "reload", "Reload a model",
        MIN_FUNCTION {
            
            if (args.size() != 1) {
                cerr << "wrong number of argments" << endl;
                return {};
            }
            if (args[0].a_type != 3){
                cerr << "argument should be a path" << endl;
                return {};
            }
            try {
                load_encoder(args[0]);
                cout << "nn setup finished" << endl;
            } catch (const std::exception &e) {
                cerr << "error during loading, keeping the current encoder: " << e.what() << endl;
            }
            return {};
        }
    };
};


void nn_terrain::load_encoder(string path_str){
    
    if (!path_str.ends_with(".ts")){
        path_str = path_str + ".ts";
    }
    auto model = std::make_unique<Backend>();
    if (model->load(std::string(path(path_str)))) {
        error("could not load " + path_str);
    }

    // GET MODEL'S METHOD PARAMETERS
    auto params = model->get_method_params(e_method);
    if (!params.size()) {
        error("method " + e_method + " not found !");
    }
    model->use_gpu(gpu);

    m_model = std::move(model);
    m_in_dim = params[0];
    m_in_ratio = params[1];
    m_out_dim = params[2];
    m_out_ratio = params[3];
    cout << "m_in_dim: " << m_in_dim << "\n m_in_ratio: " << m_in_ratio << "\n m_out_dim: " << m_out_dim << "\n m_out_ratio: " << m_out_ratio << endl;
}
    

nn_terrain::nn_terrain(const atoms &args){
          
  m_model = std::make_unique<Backend>();

    training_data["latents"] = latent_dict;
  // CHECK ARGUMENTS
  if (!args.size()) {
    return;
  } else if (args.size() == 1) { // ONE ARGUMENT (symbols) ARE GIVEN
      if (args[0].a_type == 3){
          load_encoder(args[0]);
      } else {
            cerr << "error: if one argument is given, it should be symbol" << endl;
        }
  } else { // THREE ARGUMENTS ARE GIVEN
      cerr << "error: maximum two arguments" << endl;
  }
          
//    external_path = min_devkit_path();
//    cout << external_path << endl;
    
    return;
}

nn_terrain::~nn_terrain() {

}
MIN_EXTERNAL(nn_terrain);




