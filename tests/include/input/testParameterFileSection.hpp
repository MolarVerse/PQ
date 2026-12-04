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

#include "exceptionTypes.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "input/common/beginEndSection.hpp"
#include "mmmdEngine.hpp"
#include "molecule.hpp"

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

    // NOTE: the sections take the file name for their error messages,
    //       reading an unset parameter file name throws
    _settings.fileSettings.set_parameterFileByUser(_parameterFileName);
}

inline void TestParameterFileSection::TearDown()
{
    static_cast<void>(std::filesystem::remove(_parameterFileName));
}

struct TestBeginEndSectionUtils
{
    static void processSection(
        input::BeginEndSection<ExceptionType::ParameterFileError> &section,
        const std::vector<std::string>                            &lineElements,
        size_t                                                     lineNumber
    )
    {
        section._processSection(lineElements, lineNumber);
    }

    static void processHeader(
        input::BeginEndSection<ExceptionType::ParameterFileError> &section,
        const std::vector<std::string>                            &lineElements,
        size_t                                                     lineNumber
    )
    {
        section._processHeader(lineElements, lineNumber);
    }

    static void endedNormally(
        input::BeginEndSection<ExceptionType::ParameterFileError> &section,
        bool                                                       endedNormally
    )
    {
        section._endedNormally(endedNormally);
    }
};

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_SECTION_HPP
