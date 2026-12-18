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

#ifndef TESTS__INCLUDE__INPUT__TEST_RESTART_FILE_SECTION_HPP
#define TESTS__INCLUDE__INPUT__TEST_RESTART_FILE_SECTION_HPP

#include <gtest/gtest.h>

#include "enums/thermostat.hpp"
#include "input/restartFileReader/atomSection.hpp"
#include "input/restartFileReader/boxSection.hpp"
#include "input/restartFileReader/metaDataSection.hpp"
#include "input/restartFileReader/noseHooverSection.hpp"
#include "input/restartFileReader/restartFileSection.hpp"
#include "input/restartFileReader/stepCountSection.hpp"
#include "mmmdEngine.hpp"

/**
 * @class TestBoxSection
 *
 * @brief Test fixture for testing the BoxSection class.
 *
 */
class TestBoxSection : public ::testing::Test
{
   protected:
    Settings                                                _settings;
    std::unique_ptr<input::restartFile::RestartFileSection> _section;
    std::unique_ptr<engine::Engine>                         _engine;

    void SetUp() override;

    [[nodiscard]]
    bool _wasBoxSetViaStartFile() const;
};

inline void TestBoxSection::SetUp()
{
    _section = std::make_unique<input::restartFile::BoxSection>();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);
}

inline bool TestBoxSection::_wasBoxSetViaStartFile() const
{
    return _engine->get_simulationBox().get_boxSetViaStartFile();
}

/**
 * @class TestNoseHooverSection
 *
 * @brief Test fixture for testing the NoseHooverSection class.
 *
 */
class TestNoseHooverSection : public ::testing::Test
{
   protected:
    Settings                                                _settings;
    std::unique_ptr<input::restartFile::RestartFileSection> _section;
    std::unique_ptr<engine::Engine>                         _engine;

    void SetUp() override;
};

inline void TestNoseHooverSection::SetUp()
{
    _section = std::make_unique<input::restartFile::NoseHooverSection>();
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::NOSE_HOOVER
    );

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);
}

/**
 * @class TestStepCountSection
 *
 * @brief Test fixture for testing the StepCountSection class.
 *
 */
class TestStepCountSection : public ::testing::Test
{
   protected:
    Settings                                                _settings;
    std::unique_ptr<input::restartFile::RestartFileSection> _section;
    std::unique_ptr<engine::Engine>                         _engine;

    void SetUp() override;
};

inline void TestStepCountSection::SetUp()
{
    _section = std::make_unique<input::restartFile::StepCountSection>();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);
}

/**
 * @class TestAtomSection
 *
 * @brief Test fixture for testing the AtomSection class.
 *
 */
class TestAtomSection : public ::testing::Test
{
   protected:
    Settings                                                _settings;
    std::unique_ptr<input::restartFile::RestartFileSection> _section;
    std::unique_ptr<engine::Engine>                         _engine;

    static void _processAtomLine(
        std::vector<std::string> &line,
        molsys::SimulationBox    &simulationBox,
        molsys::Molecule         &molecule
    );

    static void _processQMAtomLine(
        std::vector<std::string> &line,
        molsys::SimulationBox    &simulationBox
    );

    void SetUp() override;
};

inline void TestAtomSection::_processAtomLine(
    std::vector<std::string> &line,
    molsys::SimulationBox    &simulationBox,
    molsys::Molecule         &molecule
)
{
    input::restartFile::AtomSection::_processAtomLine(
        line,
        simulationBox,
        molecule
    );
}

inline void TestAtomSection::_processQMAtomLine(
    std::vector<std::string> &line,
    molsys::SimulationBox    &simulationBox
)
{
    input::restartFile::AtomSection::_processQMAtomLine(line, simulationBox);
}

inline void TestAtomSection::SetUp()
{
    _section = std::make_unique<input::restartFile::AtomSection>();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);
}

/**
 * @class TestMetaDataSection
 *
 * @brief Test fixture for testing the MetaDataSection class.
 *
 */
class TestMetaDataSection : public ::testing::Test
{
   protected:
    Settings                                                _settings;
    std::unique_ptr<input::restartFile::RestartFileSection> _section;
    std::unique_ptr<engine::Engine>                         _engine;

    void SetUp() override;
};

inline void TestMetaDataSection::SetUp()
{
    _section = std::make_unique<input::restartFile::MetaDataSection>();

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);
}

#endif   // TESTS__INCLUDE__INPUT__TEST_RESTART_FILE_SECTION_HPP
