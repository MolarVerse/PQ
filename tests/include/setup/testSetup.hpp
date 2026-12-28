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

#ifndef TESTS__INCLUDE__SETUP__TEST_SETUP_HPP
#define TESTS__INCLUDE__SETUP__TEST_SETUP_HPP

#include <gtest/gtest.h>

#include <cstdio>
#include <memory>

#include "constraints.hpp"
#include "engine.hpp"
#include "evaluator.hpp"
#include "generalSettings.hpp"
#include "optimizer.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

class TestSetup : public ::testing::Test
{
   protected:
    std::unique_ptr<Settings>                 _settings;
    molsys::SimulationBox                     _simulationBox;
    physicalData::PhysicalData                _physicalData;
    std::unique_ptr<ff::ForceField>           _forceField;
    std::unique_ptr<constraints::Constraints> _constraints;

    void SetUp() override;
    void TearDown() override;
};

inline void TestSetup::SetUp()
{
    _settings = std::make_unique<Settings>();

    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->finalize();

    _forceField = std::make_unique<ff::ForceField>(_settings->hybridSettings);
    _constraints =
        std::make_unique<constraints::Constraints>(_settings->constraintSettings
        );
}

/**
 * @brief the log is created by the first write, also in tests that never set
 * up the output files, and Settings::finalize() refuses to run if it exists
 */
inline void TestSetup::TearDown()
{
    static_cast<void>(std::remove("default.log"));
}

#endif
