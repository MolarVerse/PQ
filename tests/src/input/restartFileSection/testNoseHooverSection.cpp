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

#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "enums/thermostat.hpp"
#include "exceptions.hpp"
#include "restartFileReader/restartFileSection.hpp"
#include "testRestartFileSection.hpp"
#include "thermostatSettings.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

TEST_F(TestNoseHooverSection, testKeyword)
{
    EXPECT_EQ(_section->keyword(), "chi");
}

TEST_F(TestNoseHooverSection, testNumberOfArguments)
{
    size_t lineNumber = 0;
    for (size_t i = 0; i < 10; ++i)
    {
        if (i != 4)
        {
            auto line = std::vector<std::string>(i);
            EXPECT_THROW_MSG(
                _section->process(
                    line,
                    lineNumber,
                    _settings,
                    _engine->get_simulationBox()
                ),
                exc::RstFileException,
                "Error not enough arguments in line 0 for a chi entry of the "
                "nose hoover thermostat"
            );
        }
    }
}

/**
 * The restart file is 1-based (chi 1 ... chi N), the settings are 0-based.
 */
TEST_F(TestNoseHooverSection, testProcessConvertsToZeroBasedIndices)
{
    auto &nhSettings = _settings.noseHooverSettings;
    nhSettings.set_nhChainLengthByUser(3);

    size_t lineNumber = 0;

    std::vector<std::string> line1 = {"chi", "1", "0.1", "0.4"};
    std::vector<std::string> line2 = {"chi", "2", "0.2", "0.5"};
    std::vector<std::string> line3 = {"chi", "3", "0.3", "0.6"};
    _section
        ->process(line1, lineNumber, _settings, _engine->get_simulationBox());
    _section
        ->process(line2, lineNumber, _settings, _engine->get_simulationBox());
    _section
        ->process(line3, lineNumber, _settings, _engine->get_simulationBox());

    const auto expectedChi = std::map<size_t, Action>{
        {0, 0.1 * kcal_per_mol * s},
        {1, 0.2 * kcal_per_mol * s},
        {2, 0.3 * kcal_per_mol * s}
    };
    const auto expectedZeta =
        std::map<size_t, Quantity>{{0, 0.4}, {1, 0.5}, {2, 0.6}};

    EXPECT_EQ(nhSettings.get_chi(), expectedChi);
    EXPECT_EQ(nhSettings.get_zeta(), expectedZeta);
}

TEST_F(TestNoseHooverSection, testProcessRejectsZeroIndex)
{
    _settings.noseHooverSettings.set_nhChainLengthByUser(3);

    size_t                   lineNumber = 0;
    std::vector<std::string> line       = {"chi", "0", "0.1", "0.4"};

    EXPECT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 0 in restart file; chi index cannot be zero"
    );
}

/**
 * A run with a shorter chain keeps the lower levels of the restart file.
 */
TEST_F(TestNoseHooverSection, testProcessSkipsLevelsAboveChainLength)
{
    auto &nhSettings = _settings.noseHooverSettings;
    nhSettings.set_nhChainLengthByUser(3);

    size_t                   lineNumber = 0;
    std::vector<std::string> line1      = {"chi", "1", "0.1", "0.4"};
    std::vector<std::string> line4      = {"chi", "4", "0.2", "0.5"};

    _section
        ->process(line1, lineNumber, _settings, _engine->get_simulationBox());
    _section
        ->process(line4, lineNumber, _settings, _engine->get_simulationBox());

    const auto expectedChi =
        std::map<size_t, Action>{{0, 0.1 * kcal_per_mol * s}};
    const auto expectedZeta = std::map<size_t, Quantity>{{0, 0.4}};

    EXPECT_EQ(nhSettings.get_chi(), expectedChi);
    EXPECT_EQ(nhSettings.get_zeta(), expectedZeta);
}

TEST_F(TestNoseHooverSection, testProcessKeepsChiForMTKThermostat)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::NOSE_HOOVER_MTK
    );
    _settings.noseHooverSettings.set_nhChainLengthByUser(3);

    size_t                   lineNumber = 0;
    std::vector<std::string> line       = {"chi", "1", "0.1", "0.4"};

    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    const auto expectedChi =
        std::map<size_t, Action>{{0, 0.1 * kcal_per_mol * s}};

    EXPECT_EQ(_settings.noseHooverSettings.get_chi(), expectedChi);
}

/**
 * A run without a Nose-Hoover thermostat ignores the chi lines.
 */
TEST_F(TestNoseHooverSection, testProcessSkipsWithoutNoseHooverThermostat)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );

    size_t                   lineNumber = 0;
    std::vector<std::string> line       = {"chi", "4", "0.1", "0.4"};

    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    EXPECT_FALSE(_settings.noseHooverSettings.isChiAndZetaSet());
}

TEST_F(TestNoseHooverSection, testProcessRejectsZeroIndexWithoutNoseHoover)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(ThermostatType::NONE);

    size_t                   lineNumber = 0;
    std::vector<std::string> line       = {"chi", "0", "0.1", "0.4"};

    EXPECT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 0 in restart file; chi index cannot be zero"
    );
}

TEST_F(TestNoseHooverSection, testProcessRejectsDuplicateIndex)
{
    _settings.noseHooverSettings.set_nhChainLengthByUser(3);

    size_t                   lineNumber = 0;
    std::vector<std::string> line       = {"chi", "1", "0.1", "0.4"};

    _section
        ->process(line, lineNumber, _settings, _engine->get_simulationBox());

    EXPECT_THROW_MSG(
        _section->process(
            line,
            lineNumber,
            _settings,
            _engine->get_simulationBox()
        ),
        exc::RstFileException,
        "Error in line 0 in restart file; chi or zeta entry already exists"
    );
}
