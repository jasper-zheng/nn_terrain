#include "../shared/terrain_base.h"

// One inlet per control dimension and one outlet per latent dimension, with one channel per voice.
// There are as many voices as the inlet with the fewest channels has.
class mc_nn_terrain : public terrain_base<mc_nn_terrain, mc_operator<>> {
public:
    static constexpr const char *external_name = "mc.nn.terrain~";
    static constexpr const char *bundle_id = "com.jasperzheng.mc-nn-terrain-";

    terrain_arguments m_argument_docs{this};

    mc_nn_terrain(const atoms &args = {}) { setup(args); }

    void create_signal_ports() override {
        for (int d(0); d < m_in_dim; d++) {
            add_inlet("(multichannelsignal) control dimension " + std::to_string(d) + " (channels = batch)", "multichannelsignal");
        }
        for (int d(0); d < m_out_dim; d++) {
            add_outlet("(multichannelsignal) latent dimension " + std::to_string(d) + " (channels = batch)", "multichannelsignal");
        }
    }

    int in_channel(const channel_layout &layout, int voice, int dimension) const override { return layout.first_channel(dimension) + voice; }
    int out_channel(const channel_layout &layout, int voice, int dimension) const override { return dimension * layout.voices + voice; }

    long outlet_channels(long outlet) override { return outlet < m_out_dim ? m_layout.latest()->voices : 1; }

    bool inlet_channels_changed(long inlet, long channels) override {
        channel_layout layout = *m_layout.latest();
        if (inlet < 0 || inlet >= (long)layout.inlet_channels.size() || layout.inlet_channels[inlet] == channels) {
            return false;
        }
        layout.inlet_channels[inlet] = channels;
        layout.voices = *std::min_element(layout.inlet_channels.begin(), layout.inlet_channels.end());
        m_layout.publish(std::make_shared<channel_layout>(layout));
        return true;
    }
};

MIN_EXTERNAL(mc_nn_terrain);
