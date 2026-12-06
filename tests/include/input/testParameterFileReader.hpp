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

#include "fileSettings.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "mmmdEngine.hpp"
#include "molecule.hpp"
#include "parameterFileReader.hpp"
#include "parameterFileSection.hpp"

/**
 * @class TestParameterFileReader
 *
 * @brief Fixture class for testing the ParameterFileReader class
 *
 */
class TestParameterFileReader : public ::testing::Test
{
   protected:
    Settings                        _settings;
    std::unique_ptr<engine::Engine> _engine;
    std::unique_ptr<input::parameterFile::ParameterFileReader>
        _parameterFileReader;
    std::unique_ptr<input::parameterFile::ParamterFileProcessData> _processData;

    void SetUp() override;
    void TearDown() override;
};

inline void TestParameterFileReader::SetUp()
{
    static_cast<void>(std::remove("default.log"));
    auto molecule1 = molsys::Molecule();
    auto molecule2 = molsys::Molecule();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);

    _engine->get_simulationBox().addMolecule(molecule1);
    _engine->get_simulationBox().addMolecule(molecule2);

    // NOTE: the non-coulomb potential has to exist before _processData
    //       binds a reference to it
    _engine->getPotential()->makeNonCoulombPotential(
        pot::ForceFieldNonCoulomb()
    );

    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/param.param"
    );
    _parameterFileReader =
        std::make_unique<input::parameterFile::ParameterFileReader>(
            "data/parameterFileReader/param.param"
        );
    _processData =
        std::make_unique<input::parameterFile::ParamterFileProcessData>(
            *_engine->getForceField(),
            _settings.potentialSettings,
            _engine->getPotential()->getNonCoulombPotential()
        );

    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.finalize();
}

inline void TestParameterFileReader::TearDown()
{
    static_cast<void>(std::remove("default.log"));
}

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_READER_HPP
