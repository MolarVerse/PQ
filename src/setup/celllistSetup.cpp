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

#include "celllistSetup.hpp"

#include "celllist.hpp"
#include "engine.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "potentialBruteForce.hpp"
#include "potentialCellList.hpp"

namespace setup
{

    /**
     * @brief wrapper to build SetupCellList object and call setup
     *
     * @param engine
     * @param simulationBox
     */
    void setupCellList(
        const Settings                  &settings,
        std::unique_ptr<pot::Potential> &potential,
        molsys::CellList                &cellList,
        const molsys::SimulationBox     &simulationBox
    )
    {
        if (settings.generalSettings.isCellListActivated())
        {
            out::LogOutput::get().writeSetup("Cell List", true);
        }

        CellListSetup::setup(settings, potential, cellList, simulationBox);
    }

    /**
     * @brief setup cell list
     *
     * @details if cell list is activated, resize cells, setup cell list and set
     * potential to cell list potential, otherwise set potential to brute force
     * potential. The nonCoulombPotential is stored and set again to new
     * potential object.
     *
     */
    void CellListSetup::setup(
        const Settings                  &settings,
        std::unique_ptr<pot::Potential> &potential,
        molsys::CellList                &cellList,
        const molsys::SimulationBox     &simulationBox
    )
    {
        if (settings.generalSettings.isCellListActivated())
        {
            cellList.setNumberOfCells(
                settings.generalSettings.get_numberOfCells()
            );
            cellList.resizeCells();
            cellList.setup(
                simulationBox,
                settings.potentialSettings.get_coulombRadiusCutoff()
            );
            potential =
                std::make_unique<pot::PotentialCellList>(settings.hybridSettings
                );
        }
        else
        {
            potential = std::make_unique<pot::PotentialBruteForce>(
                settings.hybridSettings
            );
        }
    }

}   // namespace setup
