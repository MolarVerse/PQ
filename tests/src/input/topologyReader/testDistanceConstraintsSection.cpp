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

#include "distanceConstraintsSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "testBeginEnd.hpp"
#include "testTopologySection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/*
 * @brief Test for the DistanceConstraintsSection class
 *
 */
TEST_F(TestTopologySection, processSectionDistanceConstraints)
{
    std::vector<std::string> lineElements = {"1", "2", "1.0", "2.0", "4", "6"};
    input::topology::DistanceConstraintsSection distanceConstraintsSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };
    TestBeginEndSectionUtils::processSection(
        distanceConstraintsSection,
        lineElements,
        0
    );

    const auto& constraints           = _engine->get_constraints();
    const auto& distanceConstraint    = constraints.getDistConstraints()[0];
    const auto& simBox                = _engine->get_simulationBox();
    const auto  constraintMolecules   = distanceConstraint.get_molecules();
    const auto& constraintAtomIndices = distanceConstraint.get_atomIndices();

    EXPECT_EQ(constraints.getDistConstraints().size(), 1);
    EXPECT_EQ(
        constraintMolecules[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        constraintMolecules[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(constraintAtomIndices[0], MolecularAtomIndex{0});
    EXPECT_EQ(constraintAtomIndices[1], MolecularAtomIndex{0});
    EXPECT_EQ(distanceConstraint.get_lowerDistance(), 1.0 * angstrom);
    EXPECT_EQ(distanceConstraint.get_upperDistance(), 2.0 * angstrom);
    EXPECT_EQ(
        distanceConstraint.get_springConstant(),
        4.0 * kcal_per_mol / angstrom / angstrom
    );
    EXPECT_EQ(
        distanceConstraint.get_dSpringConstantDt(),
        6.0 * kcal_per_mol / angstrom / angstrom / fs
    );

    // not enough elements
    lineElements = {"1", "1", "1.0", "2", "1"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            distanceConstraintsSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Wrong number of arguments in topology file \"Distance Constraints\" "
        "section at line 0 - number of elements has to be 6!"
    );

    // same atom indices
    lineElements = {"1", "1", "1.0", "2", "1", "2"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            distanceConstraintsSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Topology file \"Distance Constraints\" at line 0 - atoms cannot be "
        "the same!"
    );

    // lower distance greater than upper distance
    lineElements = {"1", "2", "2.0", "1.0", "1", "2"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            distanceConstraintsSection,
            lineElements,
            0
        ),
        exc::TopologyException,
        "Topology file \"Distance Constraints\" at line 0 - lower distance "
        "cannot be greater than upper distance!"
    );
}

/**
 * @brief test if endedNormally throws exception for distance constraints
 * section
 *
 */
TEST_F(TestTopologySection, endedNormallyDistanceConstraints)
{
    input::topology::DistanceConstraintsSection distanceConstraintsSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(
            distanceConstraintsSection,
            false
        ),
        exc::TopologyException,
        "Section dist_constraints section ended abnormally in file " +
            _settings.fileSettings.get_topologyFile() + "!"
    );
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::endedNormally(
            distanceConstraintsSection,
            true
        )
    );
}
