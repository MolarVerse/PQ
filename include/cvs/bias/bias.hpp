#ifndef CVS__BIAS_HPP
#define CVS__BIAS_HPP

#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace cv
{
    /**
     * Abstract base class for bias potentials applied to a simulation box.
     *
     * This class defines the interface for bias potentials, which contribute
     * to the energy of the system and may apply forces to the simulation box.
     * Derived classes must implement the apply() method.
     */
    class Bias
    {
       public:
        virtual ~Bias() = default;

        /**
         * @brief Apply the bias to the given simulation box
         *
         * @param simulationBox The simulation box to which the bias is applied
         * @return EnergyPerMol The energy contribution from the bias
         */
        [[nodiscard]]
        virtual EnergyPerMol apply(
            const molsys::SimulationBox& simulationBox
        ) = 0;
    };
}   // namespace cv

#endif   // CVS__BIAS_HPP
