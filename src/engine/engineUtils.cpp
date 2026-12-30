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

#include "engineUtils.hpp"

#include "evaluator.hpp"

namespace engine
{
    /**
     * @brief evaluate the forces with all constraints of a geometry
     * optimization
     *
     * @details adds the distance constraint penalties and projects the forces
     * onto the SHAKE or M-SHAKE constraints, so the convergence checks see the
     * constrained forces
     *
     * @param evaluator
     * @param constraints
     * @param simulationBox
     * @param intraNonBonded
     * @param physicalData
     * @param potential
     *
     * @return EnergyPerMol the energy to minimize
     */
    EnergyPerMol EngineUtils::evaluateOptConstrained(
        opt::Evaluator                 &evaluator,
        constraints::Constraints       &constraints,
        molsys::SimulationBox          &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        physicalData::PhysicalData     &physicalData,
        const pot::Potential           &potential,
        molsys::CellList               &cellList,
        ff::ForceField                 &forceField
    )
    {
        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );

        constraints.applyStaticDistanceConstraints(simulationBox, physicalData);
        constraints.projectForces(simulationBox);

        return EngineUtils::optimizedEnergy(physicalData);
    }

    /**
     * @brief compute the energy of a geometry optimization with constraints
     *
     * @details adds the distance constraint penalties to the total energy
     *
     * @param physicalData
     *
     * @return EnergyPerMol the energy to minimize
     */
    EnergyPerMol EngineUtils::optimizedEnergy(
        const physicalData::PhysicalData &physicalData
    )
    {
        return physicalData.getTotalEnergy() +
               physicalData.get_lowerDistanceConstraints() +
               physicalData.get_upperDistanceConstraints();
    }
}   // namespace engine
