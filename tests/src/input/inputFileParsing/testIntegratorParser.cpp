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

#include "enums/integrator.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "integratorInputParser.hpp"
#include "referenceSettings.hpp"
#include "testInputFileReader.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief tests parsing the "integrator" command
 *
 * @details possible options are v-verlet - otherwise throws inputFileException.
 * The parser only stores the value; validation against the job type and
 * reference file registration happen in GeneralSettings::finalize.
 *
 */
TEST_F(TestInputFileReader, testParseIntegrator)
{
    input::IntegratorInputParser parser(_settings.generalSettings);
    const auto                   funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("integrator"));
    const auto &parseFunc = funcMap.at("integrator");

    std::vector<std::string> lineElements = {"integrator", "=", "v-verlet"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        _settings.generalSettings.get_integrator(),
        IntegratorType::VELOCITY_VERLET
    );

    _clearParser(parser);

    lineElements = {"integrator", "=", "notValid"};
    ASSERT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"notValid\" for key \"integrator\" at line 0 in input "
        "file. Allowed values: none, velocity_verlet (v_verlet)"
    );
}

/**
 * @brief the parser no longer depends on the job type or touches the reference
 * settings
 */
TEST_F(TestInputFileReader, testParseIntegratorDoesNotValidateJobType)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    input::IntegratorInputParser parser(_settings.generalSettings);
    const auto                   funcMap   = keywordFuncs(parser);
    const auto                  &parseFunc = funcMap.at("integrator");

    std::vector<std::string> lineElements = {"integrator", "=", "v-verlet"};
    EXPECT_NO_THROW(parseFunc(lineElements, 0));
    EXPECT_TRUE(_settings.referenceSettings.get_referenceFileNames().empty());
}
