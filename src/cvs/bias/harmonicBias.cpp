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

#include "cvs/bias/harmonicBias.hpp"

#include <format>
#include <string>
#include <type_traits>

#include "units/units.hpp"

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
     * @param simulationBox The simulation box containing the system.
     * @return The energy contribution from the harmonic bias and the value of
     * the collective variable it was computed from.
     */
    template <typename Q>
    BiasResult HarmonicBias<Q>::evaluate(
        const molsys::SimulationBox& simulationBox
    )
    {
        const auto value = _cv->calculate(simulationBox);
        const auto delta = _cv->difference(value, _target);

        _cv->applyBiasForce(simulationBox, _forceConstant * delta);

        return {
            .energy  = 0.5 * _forceConstant * delta * delta,
            .cvValue = AnyCVValueType{value}
        };
    }

    /**
     * Get the label of the collective variable associated with this bias.
     *
     * @return The label of the collective variable.
     */
    template <typename Q>
    CVLabel HarmonicBias<Q>::getCVLabel() const
    {
        return _cv->get_label();
    }

    /**
     * Describe the bias for the header of the CV output file.
     *
     * @details distances are given in Angstrom, angles in degrees, the force
     * constant in kcal/mol per squared unit of the CV
     *
     * @return The description of the bias.
     */
    template <typename Q>
    std::string HarmonicBias<Q>::describe() const
    {
        double target        = 0.0;
        double forceConstant = 0.0;

        if constexpr (std::is_same_v<Q, Angle>)
        {
            target = _target.numerical_value_in(deg);
            forceConstant =
                _forceConstant.numerical_value_in(kcal_per_mol / (deg * deg));
        }
        else
        {
            target        = _target.numerical_value_in(angstrom);
            forceConstant = _forceConstant.numerical_value_in(
                kcal_per_mol / (angstrom * angstrom)
            );
        }

        return std::format(
            "bias harmonic cv={} target={:.6f} k={:.6f}",
            _cv->get_label().get(),
            target,
            forceConstant
        );
    }

    template class HarmonicBias<Pos>;
    template class HarmonicBias<Angle>;
}   // namespace cv
