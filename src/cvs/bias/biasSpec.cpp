#include "cvs/bias/biasSpec.hpp"

namespace cv
{
    /**
     * @brief Adds a new bias specification to the manager
     *
     * @param spec The bias specification to add
     */
    void BiasSpecManager::add(const BiasSpec &spec) { _specs.push_back(spec); }
}   // namespace cv
