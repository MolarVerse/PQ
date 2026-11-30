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
 * @details possible options are v-verlet - otherwise throws inputFileException
 *
 */
TEST_F(TestInputFileReader, testParseIntegrator)
{
    // NOTE: this is only used because of this nonsense requirement in the input
    // file parse after all of the reworks this can be removed (HOPEFULLY)
    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);
    input::IntegratorInputParser parser(
        _settings.referenceSettings,
        _settings.generalSettings
    );
    const auto funcMap = parser.getKeywordFuncMap();
    ASSERT_TRUE(funcMap.contains("integrator"));
    const auto &parseFunc = funcMap.at("integrator");

    _settings.generalSettings.setIntegratorTypeByUser(IntegratorType::NONE);

    std::vector<std::string> lineElements = {"integrator", "=", "v-verlet"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(
        _settings.generalSettings.getIntegratorType(),
        IntegratorType::VELOCITY_VERLET
    );
    EXPECT_TRUE(_settings.referenceSettings.get_referenceFileNames().contains(
        ReferenceFiles::VELOCITY_VERLET_FILE
    ));

    _clearParser(parser);

    lineElements = {"integrator", "=", "notValid"};
    ASSERT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"notValid\" for key \"integrator\" at line 0 in input "
        "file. Allowed values: none, velocity_verlet (v_verlet)"
    );
}
