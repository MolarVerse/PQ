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
#include <vector>

#include "exceptionTypes.hpp"
#include "fileSettings.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "input/common/beginEndReader.hpp"
#include "input/common/beginEndSection.hpp"
#include "mmmdEngine.hpp"
#include "molecule.hpp"
#include "parameterFileReader.hpp"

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

    void SetUp() override;
};

inline void TestParameterFileReader::SetUp()
{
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
            "data/parameterFileReader/param.param",
            _settings.potentialSettings,
            dynamic_cast<pot::ForceFieldNonCoulomb *>(
                &_engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getForceField().get()
        );
}

struct TestBeginEndReaderUtils
{
    static const std::vector<std::unique_ptr<
        input::BeginEndSection<ExceptionType::ParameterFileError>>> &
    getSections(
        input::BeginEndReader<ExceptionType::ParameterFileError> &reader
    )
    {
        return reader._sections;
    }

    static void addSection(
        input::BeginEndReader<ExceptionType::ParameterFileError> &reader,
        std::unique_ptr<
            input::BeginEndSection<ExceptionType::ParameterFileError>> section
    )
    {
        reader._addSection(std::move(section));
    }

    static void addPossibleSectionName(
        input::BeginEndReader<ExceptionType::ParameterFileError> &reader,
        const std::string                                        &sectionName
    )
    {
        reader._addPossibleSectionName(sectionName);
    }

    static input::BeginEndSection<ExceptionType::ParameterFileError> *determineSection(
        input::BeginEndReader<ExceptionType::ParameterFileError> &reader,
        const std::vector<std::string>                           &keywords
    )
    {
        return reader._determineSection(keywords);
    }

    static void deleteSection(
        input::BeginEndReader<ExceptionType::ParameterFileError>  &reader,
        input::BeginEndSection<ExceptionType::ParameterFileError> *section
    )
    {
        reader._deleteSection(section);
    }
};

#endif   // TESTS__INCLUDE__INPUT__TEST_PARAMETER_FILE_READER_HPP
