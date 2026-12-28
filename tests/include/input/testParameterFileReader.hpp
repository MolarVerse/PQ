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

#ifndef TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_READER_HPP
#define TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_READER_HPP

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "fileSettings.hpp"
#include "forceFieldClass.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "molecule.hpp"
#include "parameterFileReader.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

/**
 * @class TestParameterFileReader
 *
 * @brief Fixture class for testing the ParameterFileReader class
 *
 */
class TestParameterFileReader : public ::testing::Test
{
   protected:
    Settings _settings;
    std::unique_ptr<input::parameterFile::ParameterFileReader>
                                    _parameterFileReader;
    molsys::SimulationBox           _simulationBox;
    pot::ForceFieldNonCoulomb       _nonCoulPotential;
    std::unique_ptr<ff::ForceField> _forceField;

    void SetUp() override;
    void TearDown() override;
};

inline void TestParameterFileReader::SetUp()
{
    static_cast<void>(std::remove("default.log"));
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.finalize();

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/param.param"
    );
    _forceField = std::make_unique<ff::ForceField>(_settings.hybridSettings);
    _parameterFileReader =
        std::make_unique<input::parameterFile::ParameterFileReader>(
            "data/parameterFileReader/param.param",
            _settings.potentialSettings,
            &_nonCoulPotential,
            _forceField.get()
        );
}

inline void TestParameterFileReader::TearDown()
{
    static_cast<void>(std::remove("default.log"));
}

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_READER_HPP
