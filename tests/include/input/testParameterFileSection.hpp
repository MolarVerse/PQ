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

#ifndef TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_SECTION_HPP
#define TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_SECTION_HPP

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>

#include "forceFieldClass.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "molecule.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

/**
 * @class TestParameterFileSection
 *
 * @brief Fixture class for testing the ParameterFileSection class
 *
 */
class TestParameterFileSection : public ::testing::Test
{
   protected:
    Settings                        _settings;
    molsys::SimulationBox           _simulationBox;
    pot::ForceFieldNonCoulomb       _nonCoulPotential;
    std::unique_ptr<ff::ForceField> _forceField;
    std::string                     _parameterFileName = "param.param";

    void SetUp() override;

    void TearDown() override;
};

inline void TestParameterFileSection::SetUp()
{
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    // NOTE: the sections take the file name for their error messages,
    //       reading an unset parameter file name throws
    _settings.fileSettings.set_parameterFileByUser(_parameterFileName);

    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.finalize();

    _forceField = std::make_unique<ff::ForceField>(_settings.hybridSettings);
}

inline void TestParameterFileSection::TearDown()
{
    static_cast<void>(std::filesystem::remove(_parameterFileName));
}

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_SECTION_HPP
