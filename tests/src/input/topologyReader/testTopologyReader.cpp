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

#include "testTopologyReader.hpp"

#include <memory>

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "constraintSettings.hpp"
#include "dihedralSection.hpp"
#include "distanceConstraintsSection.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "improperDihedralSection.hpp"
#include "jCouplingSection.hpp"
#include "shakeSection.hpp"
#include "testBeginEnd.hpp"
#include "throwWithMessage.hpp"
#include "topologyReader.hpp"
#include "topologyReaderDetail.hpp"

/**
 * @brief tests isNeeded function
 *
 * @return true if shake is enabled
 * @return true if forceField is enabled
 * @return false
 */
TEST_F(TestTopologyReader, isNeeded)
{
    Settings settings;
    EXPECT_FALSE(input::topology::isNeeded(settings));

    settings.constraintSettings.activateShakeByUser();
    EXPECT_TRUE(input::topology::isNeeded(settings));

    settings.constraintSettings.deactivateShakeByUser();
    settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    EXPECT_TRUE(input::topology::isNeeded(settings));
}

/**
 * @brief tests determineSection function
 *
 */
TEST_F(TestTopologyReader, determineSection)
{
    EXPECT_NO_THROW(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(
                *_topologyReader,
                {"shake"}
            )
    );
    EXPECT_THROW_MSG(
        const auto _ = TestBeginEndReaderUtils::determineSection(
            *_topologyReader,
            {"unknown"}
        ),
        exc::TopologyException,
        "Unknown section \"unknown\" in file "
        "\"data/topologyReader/topology.top\""
    );
}

/**
 * @brief tests reading a topology file
 */
TEST_F(TestTopologyReader, read)
{
    EXPECT_NO_THROW(_topologyReader->read());

    _settings.constraintSettings.activateShakeByUser();
    auto topologyReader = input::topology::TopologyReader(
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->getForceField().get(),
        &_engine->get_constraints()
    );
    EXPECT_NO_THROW(topologyReader.read());

    _settings.fileSettings = FileSettings{};
    EXPECT_THROW_MSG(
        input::topology::readTopologyFile(
            _settings,
            _engine->get_simulationBox(),
            _engine->getForceField().get(),
            &_engine->get_constraints(),
            _engine->getLogOutput()
        ),
        exc::InputFileException,
        "Topology file needed for requested simulation setup"
    );
}

/**
 * @brief tests the readTopologyFile function
 *
 * @note this test does not check any logic, but it is here for completeness
 */
TEST_F(TestTopologyReader, readTopologyFile)
{
    _settings.fileSettings.set_topologyFileByUser("topology.top");
    input::topology::readTopologyFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getForceField().get(),
        &_engine->get_constraints(),
        _engine->getLogOutput()
    );
}

namespace
{
    constexpr auto *TOPOLOGY_FILE = "data/topologyReader/topology.top";

    std::string notUsable(const std::string &title)
    {
        return "Section with title \"" + title +
               "\" is a valid Section for file \"" + TOPOLOGY_FILE +
               "\", but with the current configuration it cannot be used";
    }
}   // namespace

/**
 * @brief the sections that are available depend on the force field and the
 * constraints that are given to the reader
 */
TEST_F(TestTopologyReader, constructorSections)
{
    auto &simBox = _engine->get_simulationBox();

    // force field and constraints: 5 force field + 2 constraint sections
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(*_topologyReader).size(), 7);

    auto onlyForceField = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        simBox,
        _engine->getForceField().get(),
        nullptr
    );
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(onlyForceField).size(), 5);

    auto onlyConstraints = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        simBox,
        nullptr,
        &_engine->get_constraints()
    );
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(onlyConstraints).size(), 2);

    auto nothing = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        simBox,
        nullptr,
        nullptr
    );
    EXPECT_TRUE(TestBeginEndReaderUtils::getSections(nothing).empty());
}

/**
 * @brief all sections are found by their title
 */
TEST_F(TestTopologyReader, determineAllSections)
{
    const auto check = [&](const std::string &keyword, const auto &type)
    {
        const auto *section = TestBeginEndReaderUtils::determineSection(
            *_topologyReader,
            {keyword}
        );
        EXPECT_EQ(typeid(*section), type) << keyword;
    };

    check("shake", typeid(input::topology::ShakeSection));
    check("bonds", typeid(input::topology::BondSection));
    check("angles", typeid(input::topology::AngleSection));
    check("dihedrals", typeid(input::topology::DihedralSection));
    check("impropers", typeid(input::topology::ImproperDihedralSection));
    check("j-couplings", typeid(input::topology::JCouplingSection));
    check(
        "Distance-Constraints",
        typeid(input::topology::DistanceConstraintsSection)
    );
}

/**
 * @brief sections that need a force field or constraints are known but cannot
 * be used if these are missing
 */
TEST_F(TestTopologyReader, determineSectionNotAvailable)
{
    auto &simBox = _engine->get_simulationBox();

    auto noForceField = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        simBox,
        nullptr,
        &_engine->get_constraints()
    );
    for (const auto *title :
         {"bonds", "angles", "dihedrals", "impropers", "j_couplings"})
    {
        EXPECT_THROW_MSG(
            [[maybe_unused]] const auto dummy =
                TestBeginEndReaderUtils::determineSection(
                    noForceField,
                    {title}
                ),
            exc::TopologyException,
            notUsable(title)
        );
    }
    EXPECT_NO_THROW(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(noForceField, {"shake"})
    );

    auto noConstraints = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        simBox,
        _engine->getForceField().get(),
        nullptr
    );
    for (const auto *title : {"shake", "distance_constraints"})
    {
        EXPECT_THROW_MSG(
            [[maybe_unused]] const auto dummy =
                TestBeginEndReaderUtils::determineSection(
                    noConstraints,
                    {title}
                ),
            exc::TopologyException,
            notUsable(title)
        );
    }
}

/**
 * @brief a section in the file that cannot be used throws when reading
 */
TEST_F(TestTopologyReader, readSectionNotAvailable)
{
    auto reader = input::topology::TopologyReader(
        TOPOLOGY_FILE,
        _engine->get_simulationBox(),
        _engine->getForceField().get(),
        nullptr
    );
    EXPECT_THROW_MSG(reader.read(), exc::TopologyException, notUsable("SHAKE"));
}

/**
 * @brief a section that was read once cannot be read again
 */
TEST_F(TestTopologyReader, readSectionTwice)
{
    EXPECT_NO_THROW(_topologyReader->read());
    EXPECT_THROW_MSG(
        _topologyReader->read(),
        exc::TopologyException,
        std::string(
            "Section with title \"SHAKE\" has already been parsed in "
            "file \""
        ) + TOPOLOGY_FILE +
            "\""
    );
}

/**
 * @brief if no topology file is needed nothing is read, also without a name
 */
TEST_F(TestTopologyReader, readTopologyFileNotNeeded)
{
    Settings settings;
    EXPECT_NO_THROW(
        input::topology::readTopologyFile(
            settings,
            _engine->get_simulationBox(),
            nullptr,
            nullptr,
            _engine->getLogOutput()
        )
    );
}

/**
 * @brief the atom index lookup guard gives the same atoms as the plain
 * lookup, also after it went out of scope
 */
TEST_F(TestTopologyReader, atomIndexLookupGuard)
{
    auto &simBox = _engine->get_simulationBox();

    const auto [moleculeBefore, atomBefore] =
        simBox.findMoleculeByGlobalAtomIndex(3);

    {
        const input::topology::detail::AtomIndexLookupGuard guard(simBox);

        const auto [moleculeGuarded, atomGuarded] =
            simBox.findMoleculeByGlobalAtomIndex(3);
        EXPECT_EQ(moleculeGuarded, moleculeBefore);
        EXPECT_EQ(atomGuarded, atomBefore);
    }

    const auto [moleculeAfter, atomAfter] =
        simBox.findMoleculeByGlobalAtomIndex(3);
    EXPECT_EQ(moleculeAfter, moleculeBefore);
    EXPECT_EQ(atomAfter, atomBefore);
}
