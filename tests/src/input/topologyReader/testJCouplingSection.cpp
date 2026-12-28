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

#include "engine.hpp"
#include "exceptions.hpp"
#include "jCouplingSection.hpp"
#include "testBeginEnd.hpp"
#include "testTopologySection.hpp"
#include "throwWithMessage.hpp"

TEST_F(TestTopologySection, jCouplingSectionKeyword)
{
    input::topology::JCouplingSection section{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    EXPECT_EQ(section.getTitle(), "j_couplings");
}

TEST_F(TestTopologySection, jCouplingSectionEndedNormally)
{
    input::topology::JCouplingSection section{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    EXPECT_NO_THROW(TestBeginEndSectionUtils::endedNormally(section, true));
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(section, false),
        exc::TopologyException,
        "Section j_couplings section ended abnormally in file " +
            _settings.fileSettings.get_topologyFile() + "!"
    );
}

TEST_F(TestTopologySection, jCouplingSectionProcessFiveElements)
{
    input::topology::JCouplingSection section{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    // atom1, atom2, atom3, atom4, type
    std::vector<std::string> lineElements = {"1", "2", "3", "4", "9"};
    TestBeginEndSectionUtils::processSection(section, lineElements, 0);

    const auto &jCouplings = _engine->getForceField()->getJCouplings();
    ASSERT_EQ(jCouplings.size(), 1U);

    const auto molecules = jCouplings.front().get_molecules();
    ASSERT_EQ(molecules.size(), 4U);

    auto &simBox = _engine->get_simulationBox();
    EXPECT_EQ(
        molecules[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        molecules[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        molecules[2].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        molecules[3].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
}

TEST_F(TestTopologySection, jCouplingSectionThrowsOnWrongElementCount)
{
    input::topology::JCouplingSection section{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements = {"1", "2", "3"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(section, lineElements, 0),
        exc::TopologyException,
        "Wrong number of arguments in topology file j-coupling section at line "
        "0 - number of elements has to be 5!"
    );

    lineElements = {"1", "2", "3", "4", "9", "extra"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(section, lineElements, 0),
        exc::TopologyException,
        "Wrong number of arguments in topology file j-coupling section at line "
        "0 - number of elements has to be 5!"
    );
}

TEST_F(TestTopologySection, jCouplingSectionThrowsOnDuplicateAtomIndices)
{
    input::topology::JCouplingSection section{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    // atom1 == atom2 — unique check should fire.
    std::vector<std::string> lineElements = {"1", "1", "2", "3", "9"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(section, lineElements, 0),
        exc::TopologyException,
        "Topology file j-coupling section at line 0 - atoms cannot be the same!"
    );
}
