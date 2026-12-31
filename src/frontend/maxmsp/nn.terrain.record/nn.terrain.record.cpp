#include "c74_min.h"

#include "trajectory_recorder.h"

#include <string>
#include <vector>

#include "../shared/min_dictionary.h"

#include "../shared/utils.h"

using namespace c74::min;
using namespace c74::min::ui;

class nn_terrain : public object<nn_terrain>, public vector_operator<> {
    
public:
    MIN_DESCRIPTION{"Recording a multichannel signal as latent trajectories or spatial trajectories, to gather training dataset for nn.terrain."};
    MIN_TAGS        { "" };
    MIN_AUTHOR{"Jasper Shuoyang Zheng"};
    MIN_RELATED        { "nn.terrain, nn.terrain.encode, nn.terrain.record, nn~" };

    std::vector<std::unique_ptr<inlet<>>> m_inlets;
    
    
    
    outlet<>    latent_len_output   { this, "(list) Number of vectors along each trajectory", "list"};
    outlet<>    traj_num_output   { this, "(int) Number of trajectories recorded", "int"};
    
    outlet<>    dataset_output      { this, "(dictionary) Recorded dataset vectors, to be sent to nn.terrain~", "dictionary"};

    nn_terrain(const atoms &args = {});
    ~nn_terrain();
    
    
    int m_buffer_size{2048};
    // Null until the object has been given a dimensionality.
    std::unique_ptr<trajectory_recorder> m_recorder;

    vector<trajectory> m_trajs;
    
    void operator()(audio_bundle input, audio_bundle output);
    void perform(audio_bundle input, audio_bundle output);
    
    
    argument<int> latent_dim_arg {this, "dimensionality", "(int) Dimensionality of the latents or coordinates.", true};
    argument<int> buffer_arg {this, "buffer_size", "(Optional) Record the signal once per buffer, 2048 by default."};
    
    int latent_dim = 8;
    
  // BOOT STAMP
  message<> maxclass_setup{
      this, "maxclass_setup",
      [this](const c74::min::atoms &args, const int inlet) -> c74::min::atoms {
        return {};
      }};
    
    min_dict training_data = {symbol(true)};
    min_dict latent_dict = {symbol(true)};
    
    atoms latent_lengths;
    
    attribute<bool> record_latents {this, "record", false, title{"Record on/off"},
        description {"Record input signal as latents vectors, once per buffer_size."},
        setter{[this](const c74::min::atoms &args, const int inlet) -> c74::min::atoms {
            if (args[0] && !record_latents){
                if (!m_recorder){
                    cerr << "cannot record without a dimensionality" << endl;
                    return {false};
                }
                m_recorder->start(record_limit);
            } else if (!args[0] && record_latents){
                finish_take();
            }
            return args;
        }
    }};
    
    attribute<int,threadsafe::undefined,limit::clamp> record_limit {this, "record_limit", 2048, title{"Recording Limits"},
        description {"Maximum number of vectors to record; once reached, recording stops."},range{{1, 16384}}};
    queue<> m_limit_reached {this,
        MIN_FUNCTION {
            if (m_recorder->recording()){ // a new take was started before this ran
                return {};
            }
            record_latents = false;
            cwarn << "recording stopped because maximum length reached" << endl;
            return {};
        }
    };
    enum class tasks {latents, coordinates, enum_count};
    enum_map tasks_info = {"Latents", "Coordinates"};
    attribute<tasks> record_as { this, "record_as", tasks::latents, tasks_info, title{"Record As"}, description {"Record as latents or coordinates?"}, setter{ MIN_FUNCTION{
        training_data.clear();
        if (static_cast<int>(args[0]) == 0 /*tasks::latents*/) {
            training_data["latents"] = latent_dict;
        } else if (static_cast<int>(args[0]) == 1 /*tasks::coordinates*/) {
            training_data["coordinates"] = latent_dict;
        }
        training_data.touch();
        send_recordings();
        return { args[0] };
    }} };
    message<> clear_latents {this, "clear", "Clear recorded vectors",
        MIN_FUNCTION {
            latent_dict.clear();
            m_trajs.clear();
            if (m_recorder){
                m_recorder->clear();
            }
            training_data.touch();
            
            send_recordings();
            return {};
        }
    };
    
    message<> bang {this, "bang", "Resend the dataset dictionary",
        MIN_FUNCTION {
            send_recordings();
            return {};
        }
    };
    
    message<> record_latent {this, "poke", "Record just one vector from the signal",
        MIN_FUNCTION {
            if(record_latents){
                cerr << "cannot poke while recording" << endl;
                return {};
            }
            if (!m_recorder){
                cerr << "cannot poke without a dimensionality" << endl;
                return {};
            }
            trajectory traj;
            for (float value : m_recorder->latest()){
                traj.push_back({value});
            }
            m_trajs.push_back(std::move(traj));
            
            send_recordings();
            return {};
        }
    };
    
    void finish_take() {
        trajectory take = m_recorder->stop();
        if (take[0].empty()){
            return;
        }
        m_trajs.push_back(std::move(take));
        send_recordings();
    }
    
    void send_recordings() {
        if (m_trajs.empty()){
            traj_num_output.send(m_trajs.size());
            return;
        }
        latent_lengths.clear();
        for (int i(0); i < m_trajs.size(); i++){
            min_dict traj_dict = {};
            for (int z(0); z < latent_dim; z++){
                atoms result(m_trajs[i][z].begin(), m_trajs[i][z].end());
                symbol skey{z};
                c74::max::dictionary_appendatoms(traj_dict.m_instance, skey, result.size(), &result[0]);
            }
            latent_dict[std::to_string(i+1)] = traj_dict;
            latent_lengths.push_back(static_cast<int>(m_trajs[i][0].size()));
        }
        training_data.touch();
        traj_num_output.send(m_trajs.size());
        latent_len_output.send(latent_lengths);
        
        dataset_output.send("dictionary", training_data.name());
    }
    
    
};

void nn_terrain::operator()(audio_bundle input, audio_bundle output) {
    perform(input, output);
}



void nn_terrain::perform(audio_bundle input, audio_bundle output) {
    if (m_recorder && m_recorder->process(input.samples(), input.frame_count(), record_limit)){
        m_limit_reached.set();
    }
}

nn_terrain::nn_terrain(const atoms &args){

    training_data["latents"] = latent_dict;
  // CHECK ARGUMENTS
    if (!args.size()) {
        return;
    }
    if (args.size() >= 1) { // TWO ARGUMENT IS GIVEN:
      // a_type 1: int, a_type 2: float, a_type 3: symbol
      if (args[0].a_type == 1) { // (int)
          if (int(args[0]) < 1 || int(args[0]) > 1024) {
              cerr << "error: the dimension should be in the range [1, 1024]" << endl;
              return;
          }
          latent_dim = int(args[0]);
      } else {
          cerr << "error: the argument should be int (number of dimensions) in the range [1, 1024]" << endl;
      }
  }
    if (args.size() >= 2) { // TWO ARGUMENTS ARE GIVEN:
      m_buffer_size = power_ceil(int(args[1]));
  }
    if (args.size() >= 3) { // THREE ARGUMENTS ARE GIVEN
      cerr << "error: maximum one argument" << endl;
        return;
  }
    
    for (int i(0); i < latent_dim; i++) {
        std::string input_label = "(signal) latent or coordinates codes input " + std::to_string(i);
        
        m_inlets.push_back(std::make_unique<inlet<>>(this, input_label, "float"));
    }
    m_recorder = std::make_unique<trajectory_recorder>(latent_dim, m_buffer_size);
    return;
}

nn_terrain::~nn_terrain() {

}
MIN_EXTERNAL(nn_terrain);




