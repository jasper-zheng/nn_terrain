#include "../shared/terrain_base.h"

// One voice. One inlet per control dimension and one outlet per latent dimension.
class nn_terrain : public terrain_base<nn_terrain, vector_operator<>> {
public:
    static constexpr const char *external_name = "nn.terrain~";
    static constexpr const char *bundle_id = "com.jasperzheng.nn-terrain-";

    terrain_arguments m_argument_docs{this};

    nn_terrain(const atoms &args = {}) { setup(args); }

    void create_signal_ports() override {
        for (int d(0); d < m_in_dim; d++) {
            add_inlet("(signal) input from control space dimension: " + std::to_string(d), "float");
        }
        for (int d(0); d < m_out_dim; d++) {
            add_outlet("(signal) output at latent space dimension: " + std::to_string(d), "signal");
        }
    }

    int in_channel(const channel_layout &, int, int dimension) const override { return dimension; }
    int out_channel(const channel_layout &, int, int dimension) const override { return dimension; }
};

MIN_EXTERNAL(nn_terrain);
