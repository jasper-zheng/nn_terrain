#include "../shared/terrain_base.h"

// One inlet and one outlet per voice, with one channel per control or latent dimension.
// The number of voices is the first argument.
class mcs_nn_terrain : public terrain_base<mcs_nn_terrain, mc_operator<>> {
public:
    static constexpr const char *external_name = "mcs.nn.terrain~";
    static constexpr const char *bundle_id = "com.jasperzheng.mcs-nn-terrain-";

    argument<int> voices_arg {this, "voices", "Number of voices (batches). Must be the FIRST argument.", true};
    terrain_arguments m_argument_docs{this};

    int m_voices{1};

    mcs_nn_terrain(const atoms &args = {}) {
        if (args.empty()) {
            return;
        }
        if (args[0].a_type != c74::max::A_LONG) {
            cerr << "first argument (voices) should be an integer" << endl;
            return;
        }
        m_voices = int(args[0]);
        if (m_voices < 1 || m_voices > 32) {
            cerr << "voices should be a positive integer <= 32" << endl;
            return;
        }
        setup(atoms(args.begin() + 1, args.end()), m_voices);
    }

    void create_signal_ports() override {
        for (int v(0); v < m_voices; v++) {
            add_inlet("(multichannelsignal) voice " + std::to_string(v) + " control point (channels = control_dim)", "multichannelsignal");
        }
        for (int v(0); v < m_voices; v++) {
            add_outlet("(multichannelsignal) voice " + std::to_string(v) + " latent (channels = latent_dim)", "multichannelsignal");
        }
    }

    // An inlet can have too few channels. An unconnected one has a single silent channel.
    int in_channel(const channel_layout &layout, int voice, int dimension) const override {
        return dimension < layout.inlet_channels[voice] ? layout.first_channel(voice) + dimension : -1;
    }
    int out_channel(const channel_layout &, int voice, int dimension) const override { return voice * m_out_dim + dimension; }

    long outlet_channels(long outlet) override { return outlet < m_voices ? m_out_dim : 1; }

    bool inlet_channels_changed(long inlet, long channels) override {
        channel_layout layout = *m_layout.latest();
        if (inlet < 0 || inlet >= (long)layout.inlet_channels.size()) {
            return false;
        }
        layout.inlet_channels[inlet] = channels;
        m_layout.publish(std::make_shared<channel_layout>(layout));
        if (channels != m_in_dim) {
            cerr << "invalid channel number for input " << inlet << "; should be " << m_in_dim << endl;
        }
        return false;
    }
};

MIN_EXTERNAL(mcs_nn_terrain);
