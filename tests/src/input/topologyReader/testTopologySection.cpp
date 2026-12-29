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

#include "testTopologySection.hpp"

#include <ostream>
#include <vector>

#include "bondSection.hpp"
#include "exceptions.hpp"
#include "shakeSection.hpp"
#include "testBeginEnd.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief tests full process function
 *
 */
TEST_F(TestTopologySection, processShakeSection)
{
    input::topology::ShakeSection shakeSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };

    std::ofstream outputStream(_topologyFileName.c_str());

    outputStream << "shake\n";
    outputStream << "1 2 1.0 0\n";
    outputStream << "         \n";
    outputStream << "2 3 1.2 0\n";
    outputStream << "end" << '\n' << std::flush;

    outputStream.close();

    auto         lineElements = std::vector{std::string("")};
    std::fstream file(_topologyFileName.c_str());
    getline(file, lineElements[0]);

    size_t lineNumber = 1;

    EXPECT_NO_THROW(shakeSection.process(lineElements, lineNumber, file));
    const auto& constraints = _engine->get_constraints();

    EXPECT_EQ(constraints.getBondConstraints().size(), 2);

    const auto& bondConstraints = constraints.getBondConstraints();
    const auto& simBox          = _engine->get_simulationBox();

    EXPECT_EQ(
        bondConstraints[0].get_molecules()[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        bondConstraints[0].get_molecules()[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(bondConstraints[0].get_atomIndices()[0], MolecularAtomIndex{0});
    EXPECT_EQ(bondConstraints[0].get_atomIndices()[1], MolecularAtomIndex{0});
    EXPECT_EQ(bondConstraints[0].getTargetBondLength(), 1.0 * angstrom);

    EXPECT_EQ(
        bondConstraints[1].get_molecules()[0].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        bondConstraints[1].get_molecules()[1].get_molInfo(),
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(bondConstraints[1].get_atomIndices()[0], MolecularAtomIndex{0});
    EXPECT_EQ(bondConstraints[1].get_atomIndices()[1], MolecularAtomIndex{1});
    EXPECT_EQ(bondConstraints[1].getTargetBondLength(), 1.2 * angstrom);

    EXPECT_EQ(lineNumber, 5);
}

/**
 * @brief tests if incorrect number of elements is correctly handled
 *
 */
TEST_F(TestTopologySection, processShakeSectionIncorrectNumberOfElements)
{
    input::topology::ShakeSection shakeSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };

    std::ofstream outputStream(_topologyFileName.c_str());

    outputStream << "shake\n";
    outputStream << "1 2\n";
    outputStream << "end" << '\n' << std::flush;

    outputStream.close();

    auto         lineElements = std::vector{std::string("")};
    std::fstream file(_topologyFileName.c_str());
    getline(file, lineElements[0]);

    size_t lineNumber = 0;
    EXPECT_THROW_MSG(
        shakeSection.process(lineElements, lineNumber, file),
        exc::TopologyException,
        "Wrong number of arguments in topology file shake section at line 0 - "
        "number of elements has to be 3 or 4!"
    );
}

/**
 * @brief tests if same atom given twice is correctly handled
 *
 */
TEST_F(TestTopologySection, processShakeSectionSameAtomTwice)
{
    input::topology::ShakeSection shakeSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };

    std::ofstream outputStream(_topologyFileName.c_str());

    outputStream << "shake\n";
    outputStream << "1 1 1.0 0\n";
    outputStream << "end" << '\n' << std::flush;

    outputStream.close();

    auto         lineElements = std::vector{std::string("")};
    std::fstream file(_topologyFileName.c_str());
    getline(file, lineElements[0]);
    size_t lineNumber = 0;
    EXPECT_THROW_MSG(
        shakeSection.process(lineElements, lineNumber, file),
        exc::TopologyException,
        "Topology file shake section at line 0 - atoms cannot be the same!"
    );
}

/**
 * @brief tests if missing end statement is correctly handled
 *
 */
TEST_F(TestTopologySection, processShakeSectionMissingEnd)
{
    input::topology::ShakeSection shakeSection{
        _settings.fileSettings.get_topologyFile(),
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };

    std::ofstream outputStream(_topologyFileName.c_str());

    outputStream << "shake\n";
    outputStream << "1 2 1.0 0\n";
    outputStream << "         \n";
    outputStream << "2 3 1.2 0\n";
    outputStream << "" << '\n' << std::flush;

    outputStream.close();

    auto         lineElements = std::vector{std::string("")};
    std::fstream file(_topologyFileName.c_str());
    getline(file, lineElements[0]);

    size_t lineNumber = 0;

    EXPECT_THROW_MSG(
        shakeSection.process(lineElements, lineNumber, file),
        exc::TopologyException,
        "Section shake section ended abnormally in file " +
            _settings.fileSettings.get_topologyFile() + "!"
    );
}

/**
 * @brief the header has to match the title of the section
 */
TEST_F(TestTopologySection, processHeaderTitle)
{
    const auto fileName = _settings.fileSettings.get_topologyFile();

    input::topology::ShakeSection shakeSection{
        fileName,
        _engine->get_simulationBox(),
        _engine->get_constraints()
    };
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(shakeSection, {"SHAKE"}, 1)
    );
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(shakeSection, {"bonds"}, 3),
        exc::TopologyException,
        "Expected section shake not found at line 3 in file " + fileName + "!"
    );

    input::topology::BondSection bondSection{
        fileName,
        _engine->get_simulationBox(),
        *_engine->getForceField()
    };
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(bondSection, {"Bonds"}, 1)
    );
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(bondSection, {}, 2),
        exc::TopologyException,
        "Expected section bonds not found at line 2 in file " + fileName + "!"
    );
}
