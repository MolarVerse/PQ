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

#include <gtest/gtest.h>

#include <vector>

#include "intraNonBonded.hpp"
#include "intraNonBondedContainer.hpp"
#include "intraNonBondedSetup.hpp"
#include "molecule.hpp"
#include "settings.hpp"
#include "strongTypes.hpp"
#include "testSetup.hpp"

/**
 * @brief tests the setup of the intra non bonded interactions
 *
 */
TEST_F(TestSetup, setupIntraNonBonded)
{
    auto molecule                = molsys::Molecule{MolType{1}};
    auto intraNonBondedContainer = intraNonBonded::IntraNonBondedContainer(
        MolType{1},
        {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
    );
    intraNonBonded::IntraNonBonded intraNonBondedInstance;

    intraNonBondedInstance.addIntraNonBondedContainer(intraNonBondedContainer);
    _simulationBox.addMolecule({.molecule = molecule, .atoms = {}});

    _settings->generalSettings.deactivateIntraNonBondedByUser();
    setup::setupIntraNonBonded(
        intraNonBondedInstance,
        *_settings,
        _simulationBox
    );

    EXPECT_EQ(intraNonBondedInstance.getIntraNonBondedMaps().size(), 0);

    _settings->generalSettings.activateIntraNonBondedByUser();
    setup::setupIntraNonBonded(
        intraNonBondedInstance,
        *_settings,
        _simulationBox
    );

    EXPECT_EQ(intraNonBondedInstance.getIntraNonBondedMaps().size(), 1);
}
