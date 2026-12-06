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
        const auto delta =
            _cv->difference(_cv->calculate(simulationBox), _target);

        _cv->applyBiasForce(simulationBox, _forceConstant * delta);

        return 0.5 * _forceConstant * delta * delta;
    }

    template class HarmonicBias<Pos>;
    template class HarmonicBias<Angle>;
}   // namespace cv
