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
#include <mstd/error.hpp>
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
     * @return The energy contribution from the harmonic bias.
     */
    template <typename Q>
    EnergyPerMol HarmonicBias<Q>::apply(
        const molsys::SimulationBox& simulationBox
    )
    {
        _currentValue = _cv->difference(_cv->calculate(simulationBox), _target);

        _cv->applyBiasForce(simulationBox, _forceConstant * _currentValue);

        return 0.5 * _forceConstant * _currentValue * _currentValue;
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

    /**
     * Get the raw value of the collective variable associated with this bias.
     *
     * @param settings The unit settings to use for the conversion.
     * @return The raw value of the collective variable in the specified units.
     *
     * @note The returned value is not yet converted to the output units as
     * there is no output unit definition for cv values available
     */
    template <typename Q>
    double HarmonicBias<
        Q>::getRawCVValue(const UnitSettings& /*settings*/) const
    {
        if constexpr (std::is_same_v<Q, Angle>)
        {
            return _currentValue.numerical_value_in(deg);
        }
        else if constexpr (std::is_same_v<Q, Pos>)
        {
            return _currentValue.numerical_value_in(angstrom);
        }
        else
        {
            static_assert(mstd::always_false<Q>{}, "Unsupported CV unit type");
        }
    }

    template class HarmonicBias<Pos>;
    template class HarmonicBias<Angle>;
}   // namespace cv
