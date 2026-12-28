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

#ifndef TESTS__INCLUDE__ENGINE__TEST_ENGINE_HPP
#define TESTS__INCLUDE__ENGINE__TEST_ENGINE_HPP

#include <gtest/gtest.h>

#include "mmmdEngine.hpp"
#include "settings.hpp"

/**
 * @class TestEngine
 *
 * @brief Fixture for base Engine behavior, exercised through the concrete
 * MMMDEngine (an MM MD engine, used as a plain default-constructible
 * stand-in the same way other test suites already do).
 *
 */
class TestEngine : public ::testing::Test
{
   protected:
    Settings                              _settings;
    std::unique_ptr<engine::MMMDEngine>   _engine;
    std::unique_ptr<engine::EngineData>   _engineData;
    std::unique_ptr<engine::MDEngineData> _mdEngineData;

    void SetUp() override;

    void TearDown() override;
};

inline void TestEngine::SetUp()
{
    _engineData   = std::make_unique<engine::EngineData>(_settings);
    _mdEngineData = std::make_unique<engine::MDEngineData>(_settings);
    _engine       = std::make_unique<engine::MMMDEngine>(
        _settings,
        *_engineData,
        *_mdEngineData
    );
}

inline void TestEngine::TearDown() {}

#endif   // TESTS__INCLUDE__ENGINE__TEST_ENGINE_HPP
