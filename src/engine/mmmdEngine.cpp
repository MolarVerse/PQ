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

#include "mmmdEngine.hpp"

#include "celllist.hpp"
#include "forceFieldClass.hpp"
#include "interWater.hpp"
#include "intraNonBonded.hpp"
#include "intraWater.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "virial.hpp"

namespace engine
{

    /**
     * @brief calculate MM forces
     *
     */
    void MMMDEngine::calculateForces()
    {
        auto& simBox   = *_get_simulationBox();
        auto& physData = *_get_physicalData();

        _get_cellList()->updateCellList(
            simBox,
            _get_settings()->potentialSettings.get_coulombRadiusCutoff(),
            _get_settings()->generalSettings
        );

        _get_potential()->calculateForces(
            simBox,
            physData,
            *_get_cellList(),
            _get_settings()->waterModelSettings,
            _get_settings()->potentialSettings
        );

        _get_interWater()->calculate(
            simBox,
            physData,
            *_get_potential()->get_coulombPotential(),
            *_get_cellList(),
            _get_settings()->potentialSettings
        );

        _get_intraNonBonded()->calculate(
            simBox,
            physData,
            _get_settings()->potentialSettings,
            *_get_potential()->get_nonCoulombPot(),
            *_get_potential()->get_coulombPotential()
        );

        const auto virial = virial::calculateVirial(*_get_simulationBox());
        physData.set_virial(virial);

        _get_forceField()->calculateBondedInteractions(
            simBox,
            physData,
            _get_settings()->potentialSettings,
            *_get_potential()->get_nonCoulombPot(),
            *_get_potential()->get_coulombPotential()
        );

        _get_intraWater()->calculate(simBox, physData);
    }

}   // namespace engine
