#include "cvs/bias/harmonicBias.hpp"

namespace cv
{
    /**
     * Constructor for the HarmonicBias class.
     *
     * @param cv The collective variable to which the bias is applied.
     * @param target The target value for the collective variable.
     * @param forceConstant The force constant for the harmonic bias.
     */
    template <typename Q>
    HarmonicBias<Q>::HarmonicBias(
        const CollectiveVariable<Q>& cv,
        Q                            target,
        ForceConstantFor<Q>          forceConstant
    )
        : _cv(cv), _target(target), _forceConstant(forceConstant)
    {
    }

    /**
     * Apply the harmonic bias to the simulation box.
     *
     * @param box The simulation box containing the system.
     * @return The energy contribution from the harmonic bias.
     */
    template <typename Q>
    EnergyPerMol HarmonicBias<Q>::apply(const molsys::SimulationBox& box)
    {
        const auto delta = _cv->difference(_cv->calculate(box), _target);

        _cv->applyBiasForce(box, _forceConstant * delta);

        return 0.5 * _forceConstant * delta * delta;
    }
}   // namespace cv
