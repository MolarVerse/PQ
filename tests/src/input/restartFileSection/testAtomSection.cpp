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

#include <cstddef>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "atomSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "gmock/gmock.h"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "restartFileReader/atomSection.hpp"
#include "restartFileReader/restartFileSection.hpp"
#include "restartFileSection.hpp"
#include "testRestartFileSection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief tests the keyword function
 *
 */
TEST_F(TestAtomSection, keyword) { EXPECT_EQ(_section->keyword(), ""); }

/**
 * @brief tests the numberOfArguments function
 *
 */
TEST_F(TestAtomSection, numberOfArguments)
{
    size_t lineNumber = 7;
    for (size_t i = 0; i < 25; ++i)
    {
        if (i % 3 != 0 || i < 6 || i > 21)
        {
            auto line = std::vector<std::string>(i);
            ASSERT_THROW_MSG(
                _section->process(
                    line,
                    lineNumber,
                    _settings,
                    _engine->get_simulationBox()
                ),
                exc::RstFileException,
                "Error in line 7: Atom section must have 6, 9, 12, 15, 18 or "
                "21 elements"
            );
        }
    }
}

/**
 * @brief tests if moltype is not found in process function
 *
 */
TEST_F(TestAtomSection, moltypeNotFound)
{
    auto line         = std::vector<std::string>(21);
    line[2]           = "1";
    size_t lineNumber = 7;
    ASSERT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Molecule type MolType(1) not found"
    );
}

TEST_F(TestAtomSection, notEnoughElementsInLine)
{
    size_t lineNumber = 7;
    auto   line       = std::vector<std::string>(21);
    line[2]           = "1";
    for (size_t i = 3; i < 21; ++i) line[i] = "1.0";

    std::string fileName = "data/atomSection/testNotEnoughAtomsInMolecule.rst";

    auto molecule = molsys::MoleculeType(MolType{1});
    molecule.setNumberOfAtoms(3);
    _engine->get_simulationBox().get_moleculeTypes().push_back(molecule);

    std::ifstream file(fileName);
    _section->setFilePointer(&file);

    ASSERT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 10: Molecule must have 1 atoms"
    );

    line[2] = "1";

    std::string fileName2 =
        "data/atomSection/testNotEnoughAtomsInMolecule2.rst";
    std::ifstream fp2(fileName2);
    _section->setFilePointer(&fp2);

    ASSERT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 14: Molecule must have 2 atoms"
    );
}

TEST_F(TestAtomSection, numberOfArgumentsWithinMolecule)
{
    auto line = std::vector<std::string>(21);
    line[2]   = "1";
    for (size_t i = 3; i < 21; ++i) line[i] = "1.0";

    std::string fileName =
        "data/atomSection/testNumberOfArgumentsWithinMolecule.rst";

    auto molecule = molsys::MoleculeType(MolType{1});
    molecule.setNumberOfAtoms(3);
    _engine->get_simulationBox().get_moleculeTypes().push_back(molecule);

    std::ifstream file(fileName);
    _section->setFilePointer(&file);

    size_t lineNumber = 0;
    ASSERT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 2: Atom section must have 6, 9, 12, 15, 18 or 21 "
        "elements"
    );
}

TEST_F(TestAtomSection, testProcess)
{
    auto line = std::vector<std::string>(21);
    line[2]   = "1";
    for (size_t i = 3; i < 21; ++i) line[i] = "1.0";

    std::string fileName = "data/atomSection/testProcess.rst";

    auto molecule = molsys::MoleculeType(MolType{1});
    molecule.setNumberOfAtoms(3);
    _engine->get_simulationBox().add_moleculeTypes(molecule);

    auto molecule2 = molsys::MoleculeType(MolType{2});
    molecule2.setNumberOfAtoms(4);
    _engine->get_simulationBox().add_moleculeTypes(molecule2);

    std::ifstream file(fileName);
    _section->setFilePointer(&file);

    size_t lineNumber = 0;
    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    line    = std::vector<std::string>(21);
    line[2] = "2";
    for (size_t i = 3; i < 21; ++i) line[i] = "1.0";

    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    line    = std::vector<std::string>(21);
    line[2] = "1";
    for (size_t i = 3; i < 21; ++i) line[i] = "1.0";

    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    _settings.generalSettings.set_jobTypeByUser(JobType::QM_MD);

    EXPECT_EQ(_engine->get_simulationBox().getNumberOfMolecules(), 3);

    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{0})
            .get_moltype(),
        MolType{1}
    );
    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{0})
            .getNumberOfAtoms(),
        3
    );

    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{1})
            .get_moltype(),
        MolType{2}
    );
    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{1})
            .getNumberOfAtoms(),
        4
    );

    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{2})
            .get_moltype(),
        MolType{1}
    );
    EXPECT_EQ(
        _engine->get_simulationBox()
            .get_molecules(MoleculeIndex{2})
            .getNumberOfAtoms(),
        3
    );

    EXPECT_EQ(_engine->get_simulationBox().getNumberOfActiveAtoms(), 10);
}

TEST_F(TestAtomSection, testProcessAtomLine)
{
    molsys::Molecule molecule{MolType{1}};

    auto line = std::vector<std::string>(21);
    line[0]   = "Ar";
    for (size_t i = 3; i < 21; ++i)
    {
        const auto iValue = static_cast<double>(i);
        line[i]           = std::to_string(iValue + (iValue / 10.0));
    }

    _processAtomLine(line, _engine->get_simulationBox(), molecule);

    ASSERT_THAT(
        molecule.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom),
        testing::ElementsAre(stod(line[3]), stod(line[4]), stod(line[5]))
    );
    ASSERT_THAT(
        molecule.getAtomVelocity(MolecularAtomIndex{0})
            .numerical_value_in(angstrom / s),
        testing::ElementsAre(stod(line[6]), stod(line[7]), stod(line[8]))
    );
    ASSERT_THAT(
        molecule.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(stod(line[9]), stod(line[10]), stod(line[11]))
    );

    ASSERT_EQ(
        molecule.get_atoms(MolecularAtomIndex{0})->get_atomTypeName(),
        line[0]
    );
}

TEST_F(TestAtomSection, testProcessQMAtomLine)
{
    auto line = std::vector<std::string>(21);
    line[0]   = "Ar";
    for (size_t i = 3; i < 21; ++i)
    {
        const auto iValue = static_cast<double>(i);
        line[i]           = std::to_string(iValue + (iValue / 10.0));
    }

    _processQMAtomLine(line, _engine->get_simulationBox());

    _settings.generalSettings.set_jobTypeByUser(JobType::QM_MD);
    auto atoms      = _engine->get_simulationBox().getActiveAtoms();
    auto first_atom = *atoms.begin();

    ASSERT_EQ(_engine->get_simulationBox().getNumberOfActiveAtoms(), 1);
    ASSERT_THAT(
        first_atom.get_position().numerical_value_in(angstrom),
        testing::ElementsAre(stod(line[3]), stod(line[4]), stod(line[5]))
    );
    ASSERT_THAT(
        first_atom.get_velocity().numerical_value_in(angstrom / s),
        testing::ElementsAre(stod(line[6]), stod(line[7]), stod(line[8]))
    );
    ASSERT_THAT(
        first_atom.get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(stod(line[9]), stod(line[10]), stod(line[11]))
    );

    ASSERT_EQ(first_atom.get_atomTypeName(), line[0]);
}
