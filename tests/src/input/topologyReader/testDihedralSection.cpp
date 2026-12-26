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

#include "dihedralSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testBeginEnd.hpp"
#include "testTopologySection.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief test dihedral section processing one line
 *
 */
TEST_F(TestTopologySection, processSectionDihedral)
{
    std::vector<std::string>         lineElements = {"1", "2", "3", "4", "7"};
    input::topology::DihedralSection dihedralSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField(),
    };
    TestBeginEndSectionUtils::processSection(dihedralSection, lineElements, 0);

    const auto &dihedrals = _engine->getForceField()->getDihedrals();
    const auto &simBox    = _engine->get_simulationBox();

    EXPECT_EQ(dihedrals.size(), 1);
    EXPECT_EQ(
        dihedrals[0].get_molecules()[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        dihedrals[0].get_molecules()[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        dihedrals[0].get_molecules()[2].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        dihedrals[0].get_molecules()[3].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(dihedrals[0].get_atomIndices()[0], MolecularAtomIndex{0});
    EXPECT_EQ(dihedrals[0].get_atomIndices()[1], MolecularAtomIndex{0});
    EXPECT_EQ(dihedrals[0].get_atomIndices()[2], MolecularAtomIndex{1});
    EXPECT_EQ(dihedrals[0].get_atomIndices()[3], MolecularAtomIndex{2});
    EXPECT_EQ(dihedrals[0].getType(), DihedralId{7});
    EXPECT_EQ(dihedrals[0].isLinker(), false);

    lineElements = {"1", "2", "3", "4", "7", "*"};
    TestBeginEndSectionUtils::processSection(dihedralSection, lineElements, 0);
    EXPECT_EQ(dihedrals[1].isLinker(), true);

    lineElements = {"1", "1", "2", "3", "4"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            dihedralSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Topology file dihedral section at line 0 - atoms cannot be the "
        "same!"
    );

    lineElements = {"1", "2", "7"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            dihedralSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Wrong number of arguments in topology file dihedral section at "
        "line 0 - number of elements has to be 5 or 6!"
    );

    lineElements = {"1", "2", "3", "4", "7", "#"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            dihedralSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Sixth entry in topology file in dihedral section has to be a '*' or "
        "empty at line 0!"
    );
}

/**
 * @brief test if endedNormally throws exception
 *
 */
TEST_F(TestTopologySection, endedNormallyDihedral)
{
    input::topology::DihedralSection dihedralSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(dihedralSection, false),
        exc::TopologyException,
        "Section dihedrals section ended abnormally in file " +
            _settings.fileSettings.get_topologyFile() + "!"
    );
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::endedNormally(dihedralSection, true)
    );
}
