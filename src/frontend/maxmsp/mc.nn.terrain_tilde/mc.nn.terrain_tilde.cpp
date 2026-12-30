#include "../shared/terrain_base.h"

#include <numeric>

// One inlet per control dimension and one outlet per latent dimension, with one channel per voice.
// There are as many voices as the inlet with the fewest channels has.
class mc_nn_terrain : public terrain_base<mc_nn_terrain, mc_operator<>> {
public:
    static constexpr const char *external_name = "mc.nn.terrain~";
    static constexpr const char *bundle_id = "com.jasperzheng.mc-nn-terrain-";

    terrain_arguments m_argument_docs{this};

    std::vector<int> m_inlet_channels;

    mc_nn_terrain(const atoms &args = {}) { setup(args); }

    void create_signal_ports() override {
        m_inlet_channels.assign(m_in_dim, 1);
        for (int d(0); d < m_in_dim; d++) {
            add_inlet("(multichannelsignal) control dimension " + std::to_string(d) + " (channels = batch)", "multichannelsignal");
        }
        for (int d(0); d < m_out_dim; d++) {
            add_outlet("(multichannelsignal) latent dimension " + std::to_string(d) + " (channels = batch)", "multichannelsignal");
        }
    }

    int in_channel(int voice, int dimension) const override {
        const auto first = m_inlet_channels.begin();
        return std::accumulate(first, first + dimension, voice); // after the earlier inlets' channels
    }
    int out_channel(int voice, int dimension) const override { return dimension * m_voices + voice; }

    long outlet_channels(long outlet) override { return outlet < m_out_dim ? m_voices : 1; }

    bool inlet_channels_changed(long inlet, long channels) override {
        if (inlet < 0 || inlet >= (long)m_inlet_channels.size() || m_inlet_channels[inlet] == channels) {
            return false;
        }
        m_inlet_channels[inlet] = channels;
        const int voices = *std::min_element(m_inlet_channels.begin(), m_inlet_channels.end());
        if (voices != m_voices) {
            set_voices(voices);
        }
        return true;
    }
};

MIN_EXTERNAL(mc_nn_terrain);
