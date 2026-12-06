#ifndef CVS__HARMONIC_BIAS_HPP
#define CVS__HARMONIC_BIAS_HPP

#include <mstd/types.hpp>

#include "bias.hpp"
#include "cvs/cv/collectiveVariable.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace cv
{
    /**
     * Harmonic bias applied to a collective variable.
     *
     * This class represents a harmonic bias potential of the form:
     *     U = 0.5 * k * (CV - target)^2
     * where CV is the value of the collective variable, target is the desired
     * value, and k is the force constant.
     *
     * @tparam Q The quantity type associated with the collective variable.
     */
    template <typename Q>
    class HarmonicBias final : public Bias
    {
        using CV = CollectiveVariable<Q>;

        mstd::ConstRef<CV>  _cv;
        Q                   _target;
        ForceConstantFor<Q> _forceConstant;

       public:
        HarmonicBias(
            const CollectiveVariable<Q>& cv,
            Q                            target,
            ForceConstantFor<Q>          forceConstant
        );

        [[nodiscard]]
        EnergyPerMol apply(const molsys::SimulationBox& box) override;
    };
}   // namespace cv

#endif   // CVS__HARMONIC_BIAS_HPP
