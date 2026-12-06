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

#include "celllistSetup.hpp"
#include "engine.hpp"
#include "orthorhombicBox.hpp"
#include "potentialBruteForce.hpp"
#include "potentialCellList.hpp"
#include "potentialSettings.hpp"
#include "testSetup.hpp"
#include "testUtils.hpp"
#include "units/units.hpp"

/**
 * @brief test the setup cell list function after parsing input
 *
 */
TEST_F(TestSetup, setupCellList)
{
    setup::CellListSetup cellListSetup(*_engine);
    cellListSetup.setup();

    test::checkType(_engine->getPotential(), typeid(pot::PotentialBruteForce));

    _settings->potentialSettings.setCoulombRadiusCutoffByUser(4.0 * angstrom);
    _settings->generalSettings.activateCellListByUser();

    molsys::OrthorhombicBox orthoBox{
        {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
    };
    _engine->get_simulationBox().setBox(orthoBox, false);
    _engine->getCellList().setNumberOfCells(3);
    cellListSetup.setup();

    test::checkType(_engine->getPotential(), typeid(pot::PotentialCellList));

    EXPECT_NO_THROW(setup::setupCellList(*_engine));
}
