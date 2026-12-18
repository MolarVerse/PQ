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

#ifndef TESTS__INCLUDE__OUTPUT__TEST_RST_FILE_OUTPUT_HPP
#define TESTS__INCLUDE__OUTPUT__TEST_RST_FILE_OUTPUT_HPP

#include <gtest/gtest.h>

#include <fstream>
#include <memory>
#include <string>

#include "atom.hpp"
#include "enums/rstMetaData.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "rstFileOutput.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"
#include "version.hpp"

/**
 * @class TestRstFileOutput
 *
 * @brief test suite for restart file output
 *
 */
class TestRstFileOutput : public ::testing::Test
{
   protected:
    std::unique_ptr<out::RstFileOutput>    _rstFileOutput;
    std::unique_ptr<molsys::SimulationBox> _simulationBox;

    void SetUp() override;

    void TearDown() override;

    [[nodiscard]] static std::string _expectedMetaDataLine();
    static void                      _skipMetaData(std::ifstream &file);
};

inline void TestRstFileOutput::SetUp()
{
    _rstFileOutput = std::make_unique<out::RstFileOutput>("default.rst");
    _simulationBox = std::make_unique<molsys::SimulationBox>();

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);

    auto molecule1 = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);
    atom1->set_force(linalg::Vec3D(1.0, 1.0, 1.0) * kcal_per_mol / angstrom);
    atom2->set_force(linalg::Vec3D(2.0, 3.0, 4.0) * kcal_per_mol / angstrom);
    atom1->set_velocity(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom / s);
    atom2->set_velocity(linalg::Vec3D(3.0, 4.0, 5.0) * angstrom / s);
    atom1->set_name("H");
    atom2->set_name("O");
    atom1->set_partialCharge(1.0 * elementary_charge);
    atom2->set_partialCharge(-1.0 * elementary_charge);
    molecule1.set_moltype(MolType{1});
    molecule1.add_atoms(atom1);
    molecule1.add_atoms(atom2);

    auto molecule2 = molsys::Molecule();

    auto atom3 = std::make_shared<molsys::Atom>();

    atom3->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom3->set_force(linalg::Vec3D(1.0, 1.0, 1.0) * kcal_per_mol / angstrom);
    atom3->set_velocity(Vel::zero() + 1 * angstrom / s);
    atom3->set_name("Ar");
    atom3->set_partialCharge(0.0 * elementary_charge);
    molecule2.set_moltype(MolType{2});
    molecule2.add_atoms(atom3);

    _simulationBox->add_molecules(molecule1);
    _simulationBox->add_molecules(molecule2);
}

inline std::string TestRstFileOutput::_expectedMetaDataLine()
{
    const auto key =
        RestartFileMetaDataMeta::toString(RestartFileMetaData::Version);

    return std::string(RestartFileMetaDataKeyWord) + " " + std::string(key) +
           " " + CURRENT_VERSION.to_string();
}

inline void TestRstFileOutput::_skipMetaData(std::ifstream &file)
{
    std::string line;
    getline(file, line);
    EXPECT_EQ(line, _expectedMetaDataLine());
}

inline void TestRstFileOutput::TearDown()
{
    const auto errorCode = std::remove("default.rst");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.rst";
}

#endif   // TESTS__INCLUDE__OUTPUT__TEST_RST_FILE_OUTPUT_HPP
