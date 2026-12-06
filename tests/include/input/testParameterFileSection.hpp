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

#include "forceFieldNonCoulomb.hpp"
#include "mmmdEngine.hpp"
#include "molecule.hpp"
#include "parameterFileSection.hpp"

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
    std::unique_ptr<engine::Engine> _engine;
    std::string                     _parameterFileName = "param.param";
    std::unique_ptr<input::parameterFile::ParamterFileProcessData> _processData;

    void SetUp() override;

    void TearDown() override;
};

inline void TestParameterFileSection::SetUp()
{
    auto molecule1 = molsys::Molecule();
    auto molecule2 = molsys::Molecule();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);

    _engine->get_simulationBox().addMolecule(molecule1);
    _engine->get_simulationBox().addMolecule(molecule2);

    _engine->getPotential()->makeNonCoulombPotential(
        pot::ForceFieldNonCoulomb()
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

inline void TestParameterFileSection::TearDown()
{
    static_cast<void>(std::filesystem::remove(_parameterFileName));
}

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_SECTION_HPP
