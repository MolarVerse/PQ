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

#include <string>
#include <vector>

#include "enums/jobType.hpp"
#include "exceptions.hpp"
#include "potentialSettings.hpp"
#include "simulationBoxInputParser.hpp"
#include "simulationBoxSettings.hpp"
#include "testInputFileReader.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief tests parsing the "density" command
 */
TEST_F(TestInputFileReader, parseDensity)
{
    Settings settings;
    EXPECT_EQ(settings.simulationBoxSettings.is_densitySetByUser(), false);
    input::SimulationBoxInputParser parser{
        settings.simulationBoxSettings,
        settings.potentialSettings
    };
    const auto funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("density"));
    const auto& parseFunc = funcMap.at("density");

    const std::vector<std::string> lineElements = {"density", "=", "1.0"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(settings.simulationBoxSettings.get_density(), 1.0 * kg_per_litre);
    EXPECT_EQ(settings.simulationBoxSettings.is_densitySetByUser(), true);

    _clearParser(parser);

    const std::vector<std::string> lineElements2 = {"density", "=", "-1.0"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements2, 0),
        exc::InputFileException,
        "Invalid value \"-1.0\" for key \"density\" at line 0 in input file: "
        "failed validation with message Value must be greater than 0"
    );

    _clearParser(parser);

    const std::vector<std::string> zeroDensity = {"density", "=", "0"};
    EXPECT_THROW_MSG(
        parseFunc(zeroDensity, 0),
        exc::InputFileException,
        "Invalid value \"0\" for key \"density\" at line 0 in input file: "
        "failed validation with message Value must be greater than 0"
    );
}

/**
 * @brief tests parsing the "rcoulomb" command
 *
 * @details if the rcoulomb is negative it throws inputFileException
 *
 */
TEST_F(TestInputFileReader, parseCoulombRadius)
{
    Settings                        settings;
    input::SimulationBoxInputParser parser{
        settings.simulationBoxSettings,
        settings.potentialSettings
    };
    const auto funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rcoulomb"));
    const auto& parseFunc = funcMap.at("rcoulomb");

    const std::vector<std::string> lineElements = {"rcoulomb", "=", "1.0"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        settings.potentialSettings.get_coulombRadiusCutoff(),
        1.0 * angstrom
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements2 = {"rcoulomb", "=", "-1.0"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements2, 0),
        exc::InputFileException,
        "Invalid value \"-1.0\" for key \"rcoulomb\" at line 0 in input file: "
        "failed validation with message Value must be greater than 0"
    );
}

/**
 * @brief tests parsing the "rnoncoulomb" command
 *
 * @details it only sets the general non-Coulomb radius, not the water one
 */
TEST_F(TestInputFileReader, parseNonCoulombRadius)
{
    Settings                        settings;
    input::SimulationBoxInputParser parser{
        settings.simulationBoxSettings,
        settings.potentialSettings
    };
    const auto funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rnoncoulomb"));
    const auto& parseFunc = funcMap.at("rnoncoulomb");

    const std::vector<std::string> lineElements = {"rnoncoulomb", "=", "2.0"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        settings.potentialSettings.get_nonCoulombRadiusCutoff(),
        2.0 * angstrom
    );

    // the water radius was not set and therefore inherits the general one
    settings.potentialSettings.finalize(JobType::MM_MD);
    EXPECT_EQ(
        settings.potentialSettings.get_nonCoulombRadiusCutoffWater(),
        2.0 * angstrom
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements2 = {"rnoncoulomb", "=", "-1.0"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements2, 0),
        exc::InputFileException,
        "Invalid value \"-1.0\" for key \"rnoncoulomb\" at line 0 in input "
        "file: failed validation with message Value must be greater than 0"
    );
}

/**
 * @brief tests parsing the "rnoncoulomb_water" command
 *
 * @details it only sets the water non-Coulomb radius, not the general one
 */
TEST_F(TestInputFileReader, parseNonCoulombRadiusWater)
{
    Settings                        settings;
    input::SimulationBoxInputParser parser{
        settings.simulationBoxSettings,
        settings.potentialSettings
    };
    const auto funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rnoncoulomb_water"));
    const auto& parseFunc = funcMap.at("rnoncoulomb_water");

    const std::vector<std::string> lineElements = {
        "rnoncoulomb_water",
        "=",
        "3.0"
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        settings.potentialSettings.get_nonCoulombRadiusCutoffWater(),
        3.0 * angstrom
    );

    // the general radius was not set and therefore follows rcoulomb
    settings.potentialSettings.finalize(JobType::MM_MD);
    EXPECT_EQ(
        settings.potentialSettings.get_nonCoulombRadiusCutoffWater(),
        3.0 * angstrom
    );
    EXPECT_EQ(
        settings.potentialSettings.get_nonCoulombRadiusCutoff(),
        settings.potentialSettings.get_coulombRadiusCutoff()
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements2 = {
        "rnoncoulomb_water",
        "=",
        "-1.0"
    };
    EXPECT_THROW_MSG(
        parseFunc(lineElements2, 0),
        exc::InputFileException,
        "Invalid value \"-1.0\" for key \"rnoncoulomb_water\" at line 0 in "
        "input file: failed validation with message Value must be greater than "
        "0"
    );

    _clearParser(parser);

    const std::vector<std::string> zeroRadius = {"rnoncoulomb_water", "=", "0"};
    EXPECT_THROW_MSG(
        parseFunc(zeroRadius, 0),
        exc::InputFileException,
        "Invalid value \"0\" for key \"rnoncoulomb_water\" at line 0 in "
        "input file: failed validation with message Value must be greater than "
        "0"
    );
}

TEST_F(TestInputFileReader, parseInitVelocities)
{
    Settings                        settings;
    input::SimulationBoxInputParser parser{
        settings.simulationBoxSettings,
        settings.potentialSettings
    };
    const auto funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("init_velocities"));
    const auto& parseFunc = funcMap.at("init_velocities");

    const std::vector<std::string> lineElements = {
        "init_velocities",
        "=",
        "true"
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        settings.simulationBoxSettings.get_initializeVelocities(),
        InitVelocities::TRUE
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements2 = {
        "init_velocities",
        "=",
        "false"
    };
    parseFunc(lineElements2, 0);
    EXPECT_EQ(
        settings.simulationBoxSettings.get_initializeVelocities(),
        InitVelocities::FALSE
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements3 = {
        "init_velocities",
        "=",
        "force"
    };
    parseFunc(lineElements3, 0);
    EXPECT_EQ(
        settings.simulationBoxSettings.get_initializeVelocities(),
        InitVelocities::FORCE
    );

    _clearParser(parser);

    const std::vector<std::string> lineElements4 = {
        "init_velocities",
        "=",
        "wrongKeyword"
    };
    EXPECT_THROW_MSG(
        parseFunc(lineElements4, 0),
        exc::InputFileException,
        "Invalid value \"wrongKeyword\" for key \"init_velocities\" at line 0 "
        "in input file. Allowed values: false, true, force"
    );
}
