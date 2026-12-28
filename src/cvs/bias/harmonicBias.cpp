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
        const Q&                     target,
        const ForceConstantFor<Q>&   forceConstant
    )
        : _cv(cv),
          _target(target),
          _forceConstant(forceConstant),
          _steerProtocol(SteerProtocol<Q>::fixed(target))
    {
    }

    /**
     * Constructor for the HarmonicBias class with a steering protocol.
     *
     * @param cv The collective variable to which the bias is applied.
     * @param target The target value for the collective variable.
     * @param forceConstant The force constant for the harmonic bias.
     * @param steerProtocol The steering protocol defining the time-dependent
     * target.
     */
    template <typename Q>
    HarmonicBias<Q>::HarmonicBias(
        const CollectiveVariable<Q>& cv,
        const Q&                     target,
        const ForceConstantFor<Q>&   forceConstant,
        const SteerProtocol<Q>&      steerProtocol
    )
        : _cv(cv),
          _target(target),
          _forceConstant(forceConstant),
          _steerProtocol(steerProtocol)
    {
    }

    /**
     * Apply the harmonic bias to the simulation box.
     *
     * @param simulationBox The simulation box containing the system.
     * @return The energy and virial contribution from the harmonic bias.
     */
    template <typename Q>
    std::pair<EnergyPerMol, VirialPerMol> HarmonicBias<Q>::evaluate(
        const molsys::SimulationBox& simulationBox
    )
    {
        const auto value  = _cv->calculate(simulationBox);
        const auto energy = _energyAt(value, _steerProtocol.atStep(_step));
        const auto delta = _cv->difference(value, _steerProtocol.atStep(_step));

        const auto virial =
            _cv->applyBiasForce(simulationBox, _forceConstant * delta);

        if (_steerProtocol.isMoving())
        {
            _work +=
                _energyAt(value, _steerProtocol.atStep(_step + 1)) - energy;
            ++_step;
        }

        return {energy, virial};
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
     * @details the target and the force constant are given in the units of the
     * CV file: Angstrom and kcal/mol/Angstrom^2 for distances, degrees and
     * kcal/mol/rad^2 for angles
     *
     * @return The description of the bias.
     */
    template <typename Q>
    std::string HarmonicBias<Q>::getDescription() const
    {
        if constexpr (std::is_same_v<Q, Angle>)
        {
            return std::format(
                "harmonic cv={} target={:.10g} deg k={:.10g} kcal/mol/rad^2",
                _cv->get_label().get(),
                _target.numerical_value_in(deg),
                _forceConstant.numerical_value_in(kcal_per_mol / (rad * rad))
            );
        }
        else
        {
            return std::format(
                "harmonic cv={} target={:.10g} Angstrom k={:.10g} "
                "kcal/mol/Angstrom^2",
                _cv->get_label().get(),
                _target.numerical_value_in(angstrom),
                _forceConstant.numerical_value_in(
                    kcal_per_mol / (angstrom * angstrom)
                )
            );
        }
    }

    /**
     * Compute the harmonic bias energy at a given value and target.
     *
     * @param value The current value of the collective variable.
     * @param target The target value of the collective variable.
     * @return The harmonic bias energy.
     */
    template <typename Q>
    EnergyPerMol HarmonicBias<Q>::_energyAt(
        const Q& value,
        const Q& target
    ) const
    {
        const auto delta = _cv->difference(value, target);
        return 0.5 * _forceConstant * delta * delta;
    }

    template class HarmonicBias<Pos>;
    template class HarmonicBias<Angle>;
}   // namespace cv
