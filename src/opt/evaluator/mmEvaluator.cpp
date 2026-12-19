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

#include "mmEvaluator.hpp"

#include "intraNonBonded.hpp"
#include "settings.hpp"

namespace opt
{

    /**
     * @brief update forces
     *
     */
    void MMEvaluator::evaluate(
        physicalData::PhysicalData&     physicalData,
        molsys::SimulationBox&          simulationBox,
        intraNonBonded::IntraNonBonded& intraNonBonded,
        const pot::Potential&           potential
    )
    {
        simulationBox.updateOldForces();
        simulationBox.resetForces();

        const auto& potentialSettings = _getSettings().potentialSettings;

        _getCellList().updateCellList(
            simulationBox,
            potentialSettings.get_coulombRadiusCutoff(),
            _getSettings().generalSettings
        );

        potential.calculateForces(
            simulationBox,
            physicalData,
            _getCellList(),
            _getSettings().waterModelSettings,
            potentialSettings
        );

        intraNonBonded.calculate(
            simulationBox,
            physicalData,
            potentialSettings,
            *potential.get_nonCoulombPot(),
            *potential.get_coulombPotential()
        );

        _getForceField().calculateBondedInteractions(
            simulationBox,
            physicalData,
            potentialSettings,
            *potential.get_nonCoulombPot(),
            *potential.get_coulombPotential()
        );
    }

}   // namespace opt
