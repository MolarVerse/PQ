/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#ifndef CVS__BIAS__HARMONIC_BIAS_HPP
#define CVS__BIAS__HARMONIC_BIAS_HPP

#include <mstd/types.hpp>
#include <string>

#include "bias.hpp"
#include "cvs/bias/steerProtocol.hpp"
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
     *     or, if an end target is specified, a time-dependent target can be
     * used: U = 0.5 * k * (CV - target(t))^2
     * where CV is the value of the
     * collective variable, target is the desired value, and k is the force
     * constant.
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
        SteerProtocol<Q>    _steerProtocol;
        size_t              _step = 0;
        EnergyPerMol        _work = EnergyPerMol::zero();

       public:
        HarmonicBias(
            const CollectiveVariable<Q>& cv,
            const Q&                     target,
            const ForceConstantFor<Q>&   forceConstant
        );
        HarmonicBias(
            const CollectiveVariable<Q>& cv,
            const Q&                     target,
            const ForceConstantFor<Q>&   forceConstant,
            const SteerProtocol<Q>&      steerProtocol
        );

        [[nodiscard]]
        std::pair<EnergyPerMol, VirialPerMol> evaluate(
            const molsys::SimulationBox& simulationBox
        ) override;

        [[nodiscard]]
        CVLabel getCVLabel() const override;

        [[nodiscard]]
        std::string getDescription() const override;

       private:
        [[nodiscard]]
        EnergyPerMol _energyAt(const Q& value, const Q& target) const;
    };
}   // namespace cv

#endif   // CVS__BIAS__HARMONIC_BIAS_HPP
