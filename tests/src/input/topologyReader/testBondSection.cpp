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

#include <string>
#include <vector>

#include "bondSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "testBeginEnd.hpp"
#include "testTopologySection.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief test bond section processing one line
 *
 */
TEST_F(TestTopologySection, processSectionBond)
{
    std::vector<std::string>     lineElements = {"1", "2", "7"};
    input::topology::BondSection bondSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    TestBeginEndSectionUtils::processSection(bondSection, lineElements, 0);

    const auto& bonds  = _engine->getForceField()->getBonds();
    const auto& simBox = _engine->get_simulationBox();

    EXPECT_EQ(bonds.size(), 1);
    EXPECT_EQ(
        bonds[0].get_molecules()[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        bonds[0].get_molecules()[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(bonds[0].get_atomIndices()[0], MolecularAtomIndex{0});
    EXPECT_EQ(bonds[0].get_atomIndices()[1], MolecularAtomIndex{0});
    EXPECT_EQ(bonds[0].getType(), BondId{7});
    EXPECT_EQ(bonds[0].isLinker(), false);

    lineElements = {"1", "2", "7", "*"};
    TestBeginEndSectionUtils::processSection(bondSection, lineElements, 0);
    EXPECT_EQ(bonds[1].isLinker(), true);

    lineElements = {"1", "1", "7"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(bondSection, lineElements, 0),
        exc::TopologyException,
        "Topology file bond section at line 0 - atoms cannot be the same!"
    );

    lineElements = {"1", "2", "7", "1", "2"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(bondSection, lineElements, 0),
        exc::TopologyException,
        "Wrong number of arguments in topology file bond section at line 0 - "
        "number of elements has to be 3 or 4!"
    );

    lineElements = {"1", "2", "7", "#"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(bondSection, lineElements, 0),
        exc::TopologyException,
        "Forth entry in topology file in bond section has to be a '*' or empty "
        "at line 0!"
    );
}

/**
 * @brief test if endedNormally throws exception
 *
 */
TEST_F(TestTopologySection, endedNormallyBond)
{
    input::topology::BondSection bondSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(bondSection, false),
        exc::TopologyException,
        "Section bonds section ended abnormally in file " +
            _settings.fileSettings.get_topologyFile() + "!"
    );
    EXPECT_NO_THROW(TestBeginEndSectionUtils::endedNormally(bondSection, true));
}
