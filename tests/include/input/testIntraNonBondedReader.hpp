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

#ifndef TESTS__INCLUDE__INPUT__TEST_INTRA_NON_BONDED_READER_HPP
#define TESTS__INCLUDE__INPUT__TEST_INTRA_NON_BONDED_READER_HPP

#include <gtest/gtest.h>

#include "generalSettings.hpp"
#include "intraNonBonded.hpp"
#include "intraNonBondedReader.hpp"
#include "moleculeType.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

/**
 * @class TestIntraNonBondedReader
 *
 * @brief Fixture class for testing the IntraNonBondedReader class
 *
 */
class TestIntraNonBondedReader : public ::testing::Test
{
   protected:
    Settings _settings;
    std::unique_ptr<input::intraNonBondedReader::IntraNonBondedReader>
                                   _intraNonBondedReader;
    molsys::SimulationBox          _simulationBox;
    intraNonBonded::IntraNonBonded _intraNonBonded;

    void SetUp() override;
};

inline void TestIntraNonBondedReader::SetUp()
{
    auto molecule1 = molsys::MoleculeType();
    molecule1.setNumberOfAtoms(3);
    molecule1.set_moltype(MolType{0});
    molecule1.set_name("molecule1");

    _simulationBox.add_moleculeTypes(molecule1);
    _settings.generalSettings.activateIntraNonBondedByUser();

    _intraNonBondedReader =
        std::make_unique<input::intraNonBondedReader::IntraNonBondedReader>(
            "data/intraNonBondedReader/intraNonBonded.dat"
        );
}

#endif   // TESTS__INCLUDE__INPUT__TEST_INTRA_NON_BONDED_READER_HPP
