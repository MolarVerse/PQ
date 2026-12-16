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

#include "intraNonBondedSetup.hpp"

#include "engine.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"

namespace setup
{

    /**
     * @brief wrapper to construct IntraNonBondedSetup object and setup the
     * intra non bonded interactions
     *
     * @param engine
     */
    void setupIntraNonBonded(
        engine::Engine        &engine,
        const Settings        &settings,
        molsys::SimulationBox &simulationBox
    )
    {
        if (!settings.generalSettings.isIntraNonBondedActivated())
            return;

        out::LogOutput::get().writeSetup("Intra Non-Bonded Interactions", true);

        IntraNonBondedSetup intraNonBondedSetup(
            engine,
            settings,
            simulationBox
        );
        intraNonBondedSetup.setup();
    }

    /**
     * @brief Construct a new Intra Non Bonded Setup:: Intra Non Bonded Setup
     * object
     *
     * @param engine
     */
    IntraNonBondedSetup::IntraNonBondedSetup(
        engine::Engine        &engine,
        const Settings        &settings,
        molsys::SimulationBox &simulationBox
    )
        : _engine(engine), _settings(settings), _simulationBox(simulationBox)
    {
    }

    /**
     * @brief Setup intra non bonded interactions
     *
     * @details Setup the coulombPotential and nonCoulombPotential in the
     * IntraNonBonded class. Then the IntraNonBonded maps vector is filled with
     * all single intraNonBonded maps. A single intraNonBonded map is a class
     * containing the molecule pointer and the IntraNonBonded container which
     * represents the molecule type of the molecule pointer.
     *
     */
    void IntraNonBondedSetup::setup()
    {
        auto       &intraNonBonded = _engine.get_intraNonBonded();
        const auto &potential      = _engine.getPotential();
        const auto &coulombPot     = potential->getCoulombPotSharedPtr();

        intraNonBonded.setCoulombPotential(coulombPot);

        intraNonBonded.fillIntraNonBondedMaps(_simulationBox);
    }

}   // namespace setup
