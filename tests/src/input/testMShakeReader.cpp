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

#include "testMShakeReader.hpp"

#include <gtest/gtest.h>

#include <format>
#include <string>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "mShakeReader.hpp"
#include "mShakeReference.hpp"
#include "moleculeType.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

TEST_F(TestMShakeReader, testConstructor)
{
    const auto reader = input::mShake::MShakeReader(
        _settings,
        *_constraints,
        _simulationBox,
        "notExistingFile"
    );
    EXPECT_EQ(reader.getFileName(), "notExistingFile");
}

TEST_F(TestMShakeReader, testProcessCommentLine)
{
    auto reader = input::mShake::MShakeReader(
        _settings,
        *_constraints,
        _simulationBox,
        "data/mshakeReader/mshake.dat"
    );
    std::string commentLine     = "# this is a comment line";
    auto        mShakeReference = constraints::MShakeReference();

    const auto error_message = std::format(
        "Unknown command in mShake file at line 0! The M-Shake file "
        "should be in the form a an extended xyz file. Here, the "
        "comment line should contain the molecule type from the "
        "moldescriptor file in the following form: 'MolType = 1;'. "
        "Please note that the syntax parsing works exactly like in the "
        "input file. Thus, it is case insensitive and the commands are "
        "separated by semicolons. Furthermore, the spaces around the "
        "'=' sign can be of arbitrary length (including also no spaces "
        "at all)."
    );

    EXPECT_THROW_MSG(
        reader.processCommentLine(commentLine, mShakeReference),
        exc::MShakeFileException,
        error_message
    );

    commentLine = "MolType = 1;";

    EXPECT_THROW_MSG(
        reader.processCommentLine(commentLine, mShakeReference),
        exc::MShakeFileException,
        "Molecule type MolType(1) not found"
    );

    auto molType = molsys::MoleculeType(MolType{1});
    _simulationBox.add_moleculeTypes(molType);

    reader.processCommentLine(commentLine, mShakeReference);
    EXPECT_EQ(mShakeReference.getMoleculeType().get_moltype(), MolType{1});
}

TEST_F(TestMShakeReader, testProcessAtomLines)
{
    auto reader = input::mShake::MShakeReader(
        _settings,
        *_constraints,
        _simulationBox,
        "data/mshakeReader/mshake.dat"
    );
    auto        mShakeReference = constraints::MShakeReference();
    const auto *atomLine1       = "H 0.0 0.0 0.0";
    const auto *atomLine2       = "O 1.0 1.0 1.0  #asdfasdf";
    const auto *atomLine3       = "C 2.0 2.0 2.0 0.0";

    auto atomLines = std::vector<std::string>{atomLine1, atomLine2, atomLine3};

    const auto error_message = std::format(
        "Wrong number of elements in atom lines in mShake file "
        "starting at line 0! The M-Shake file should be in the form a "
        "an extended xyz file. Therefore, this line should contain the "
        "atom type and the coordinates of the atom."
    );

    EXPECT_THROW_MSG(
        reader.processAtomLines(atomLines, mShakeReference),
        exc::MShakeFileException,
        error_message
    );

    auto molType = molsys::MoleculeType(MolType{1});
    mShakeReference.setMoleculeType(molType);

    atomLines = std::vector<std::string>{atomLine1};

    EXPECT_THROW_MSG(
        reader.processAtomLines(atomLines, mShakeReference),
        exc::MShakeFileException,
        "Molecule type MolType(1) has only one atom. M-Shake requires at least "
        "two atoms."
    );

    atomLine1 = "H 0.0 0.0 0.0";
    atomLine2 = "O 1.0 1.0 1.0  #asdfasdf";
    atomLine3 = "C 2.0 2.0 2.0   ";

    atomLines = std::vector<std::string>{atomLine1, atomLine2, atomLine3};

    EXPECT_THROW_MSG(
        reader.processAtomLines(atomLines, mShakeReference),
        exc::MShakeFileException,
        "Atom names in mShake file at line 0 do not match the atom names of "
        "the molecule type! The M-Shake file should be in the form a an "
        "extended xyz file. Therefore, the atom names in the atom lines should "
        "match the atom names of the molecule type from the restart file."
    );

    molType.add_atomNames("H");
    molType.add_atomNames("O");
    molType.add_atomNames("C");

    mShakeReference.setMoleculeType(molType);

    reader.processAtomLines(atomLines, mShakeReference);

    auto atoms = mShakeReference.getAtoms();

    EXPECT_EQ(atoms.size(), 3);
    EXPECT_EQ(atoms[0].get_name(), "H");
    EXPECT_EQ(atoms[1].get_name(), "O");
    EXPECT_EQ(atoms[2].get_name(), "C");
    EXPECT_NEAR(
        atoms[0].get_position()[0].numerical_value_in(angstrom),
        0.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[0].get_position()[1].numerical_value_in(angstrom),
        0.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[0].get_position()[2].numerical_value_in(angstrom),
        0.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[1].get_position()[0].numerical_value_in(angstrom),
        1.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[1].get_position()[1].numerical_value_in(angstrom),
        1.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[1].get_position()[2].numerical_value_in(angstrom),
        1.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[2].get_position()[0].numerical_value_in(angstrom),
        2.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[2].get_position()[1].numerical_value_in(angstrom),
        2.0,
        1e-15
    );
    EXPECT_NEAR(
        atoms[2].get_position()[2].numerical_value_in(angstrom),
        2.0,
        1e-15
    );
}

TEST_F(TestMShakeReader, testReadMemberFunction)
{
    _settings.fileSettings.set_mShakeFileByUser("data/mshakeReader/mshake.dat");

    auto molType = molsys::MoleculeType(MolType{1});
    molType.add_atomNames("H");
    molType.add_atomNames("O");
    molType.add_atomNames("C");
    _simulationBox.add_moleculeTypes(molType);

    auto molType2 = molsys::MoleculeType(MolType{2});
    molType2.add_atomNames("H");
    molType2.add_atomNames("O");
    _simulationBox.add_moleculeTypes(molType2);

    input::mShake::readMShake(_settings, *_constraints, _simulationBox);

    auto mShakeReferences = _constraints->getMShakeReferences();

    EXPECT_EQ(mShakeReferences.size(), 2);
    EXPECT_EQ(mShakeReferences[0].getMoleculeType().get_moltype(), MolType{1});
    EXPECT_EQ(mShakeReferences[1].getMoleculeType().get_moltype(), MolType{2});
    EXPECT_EQ(mShakeReferences[0].getAtoms().size(), 3);
    EXPECT_EQ(mShakeReferences[1].getAtoms().size(), 2);
    EXPECT_EQ(mShakeReferences[0].getAtoms()[0].get_name(), "H");
    EXPECT_EQ(mShakeReferences[0].getAtoms()[1].get_name(), "O");
    EXPECT_EQ(mShakeReferences[0].getAtoms()[2].get_name(), "C");
    EXPECT_EQ(mShakeReferences[1].getAtoms()[0].get_name(), "H");
    EXPECT_EQ(mShakeReferences[1].getAtoms()[1].get_name(), "O");
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[0],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[1],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[2],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[0],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[1],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[2],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[0],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[1],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[2],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[0],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[1],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[2],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[0],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[1],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[2],
        1.0 * angstrom
    );
}

TEST_F(TestMShakeReader, testRead)
{
    auto reader = input::mShake::MShakeReader(
        _settings,
        *_constraints,
        _simulationBox,
        "data/mshakeReader/mshake.dat"
    );

    auto molType = molsys::MoleculeType(MolType{1});
    molType.add_atomNames("H");
    molType.add_atomNames("O");
    molType.add_atomNames("C");
    _simulationBox.add_moleculeTypes(molType);

    auto molType2 = molsys::MoleculeType(MolType{2});
    molType2.add_atomNames("H");
    molType2.add_atomNames("O");
    _simulationBox.add_moleculeTypes(molType2);

    reader.read();

    auto mShakeReferences = _constraints->getMShakeReferences();

    EXPECT_EQ(mShakeReferences.size(), 2);
    EXPECT_EQ(mShakeReferences[0].getMoleculeType().get_moltype(), MolType{1});
    EXPECT_EQ(mShakeReferences[1].getMoleculeType().get_moltype(), MolType{2});
    EXPECT_EQ(mShakeReferences[0].getAtoms().size(), 3);
    EXPECT_EQ(mShakeReferences[1].getAtoms().size(), 2);
    EXPECT_EQ(mShakeReferences[0].getAtoms()[0].get_name(), "H");
    EXPECT_EQ(mShakeReferences[0].getAtoms()[1].get_name(), "O");
    EXPECT_EQ(mShakeReferences[0].getAtoms()[2].get_name(), "C");
    EXPECT_EQ(mShakeReferences[1].getAtoms()[0].get_name(), "H");
    EXPECT_EQ(mShakeReferences[1].getAtoms()[1].get_name(), "O");
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[0],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[1],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[0].get_position()[2],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[0],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[1],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[1].get_position()[2],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[0],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[1],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[0].getAtoms()[2].get_position()[2],
        2.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[0],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[1],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[0].get_position()[2],
        0.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[0],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[1],
        1.0 * angstrom
    );
    EXPECT_EQ(
        mShakeReferences[1].getAtoms()[1].get_position()[2],
        1.0 * angstrom
    );
}
