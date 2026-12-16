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

#include <memory>

#include "celllist.hpp"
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
    molsys::CellList                cellList;
    std::unique_ptr<pot::Potential> potential =
        std::make_unique<pot::PotentialBruteForce>(_settings->hybridSettings);
    setup::CellListSetup::setup(
        *_settings,
        potential,
        cellList,
        _simulationBox
    );

    test::checkType(potential, typeid(pot::PotentialBruteForce));

    _settings->potentialSettings.setCoulombRadiusCutoffByUser(4.0 * angstrom);
    _settings->generalSettings.activateCellListByUser();

    molsys::OrthorhombicBox orthoBox{
        {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
    };
    _simulationBox.setBox(orthoBox, false);
    cellList.setNumberOfCells(3);
    setup::CellListSetup::setup(
        *_settings,
        potential,
        cellList,
        _simulationBox
    );

    test::checkType(potential, typeid(pot::PotentialCellList));

    EXPECT_NO_THROW(
        setup::setupCellList(*_settings, potential, cellList, _simulationBox)
    );
}
