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

#include "exceptions.hpp"
#include "generalInputParser.hpp"
#include "generalSettings.hpp"
#include "testInputFileReader.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief tests parsing the "jobType" command
 *
 * @details if the jobType is not valid it throws inputFileException - possible
 * jobTypes are: mm-md
 *
 */
TEST_F(TestInputFileReader, JobType)
{
    GeneralSettings           generalSettings;
    input::GeneralInputParser parser(generalSettings);
    const auto&               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("jobType"));
    const auto& parseFunc = funcMap.at("jobType");

    std::vector<std::string> lineElements = {"jobType", "=", "mm-md"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_jobType(), JobType::MM_MD);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);

    _clearParser(parser);

    lineElements = {"jobType", "=", "qm-md"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_jobType(), JobType::QM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), true);

    _clearParser(parser);

    lineElements = {"jobType", "=", "qm-rpmd"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_jobType(), JobType::RING_POLYMER_QM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), true);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), true);

    _clearParser(parser);

    lineElements = {"jobType", "=", "mm-opt"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_jobType(), JobType::MM_OPT);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), true);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);

    _clearParser(parser);

    lineElements = {"jobType", "=", "mm-hessian"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_jobType(), JobType::MM_HESSIAN);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);

    _clearParser(parser);

    lineElements = {"jobType", "=", "notValid"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"notValid\" for key \"jobType\" at line 0 in input "
        "file: Invalid job type specified - possible values are:\n"
        "- mm-opt\n"
        "- mm-hessian\n"
        "- mm-md\n"
        "- qm-md\n"
        "- qm-rpmd\n"
        "- qmmm-md\n"
    );
}

/**
 * @brief tests parsing the "ignore_restart_version_mismatch" command
 *
 */
TEST_F(TestInputFileReader, parseIgnoreRestartVersionMismatch)
{
    GeneralSettings           generalSettings;
    input::GeneralInputParser parser{generalSettings};
    const auto                funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("ignore_restart_version_mismatch"));
    const auto& parseFunc = funcMap.at("ignore_restart_version_mismatch");

    EXPECT_FALSE(generalSettings.get_ignoreRestartVersionMismatch());

    std::vector<std::string> lineElements = {
        "ignore_restart_version_mismatch",
        "=",
        "true"
    };
    parseFunc(lineElements, 0);
    EXPECT_TRUE(generalSettings.get_ignoreRestartVersionMismatch());

    _clearParser(parser);

    lineElements = {"ignore_restart_version_mismatch", "=", "false"};
    parseFunc(lineElements, 0);
    EXPECT_FALSE(generalSettings.get_ignoreRestartVersionMismatch());

    _clearParser(parser);

    lineElements = {"ignore_restart_version_mismatch", "=", "maybe"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"maybe\" for key \"ignore_restart_version_mismatch\" "
        "at line 0 in input file: Invalid value for "
        "ignore_restart_version_mismatch"
    );
}

/**
 * @brief tests parsing the "floatingPointType" command
 *
 */
TEST_F(TestInputFileReader, parseFloatingPointType)
{
    GeneralSettings           generalSettings;
    input::GeneralInputParser parser{generalSettings};
    const auto                funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("floating_point_type"));
    const auto& parseFunc = funcMap.at("floating_point_type");

    std::vector<std::string> lineElements = {
        "floating_point_type",
        "=",
        "float"
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_floatingPointType(), FPType::FLOAT);

    _clearParser(parser);

    lineElements = {"floating_point_type", "=", "double"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.get_floatingPointType(), FPType::DOUBLE);

    _clearParser(parser);

    lineElements = {"floating_point_type", "=", "notValid"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"notValid\" for key \"floating_point_type\" at line 0 "
        "in input file. Allowed values: float, double"
    );
}

/**
 * @brief tests parsing the "random_seed" command
 *
 */
TEST_F(TestInputFileReader, parseRandomSeed)
{
    GeneralSettings           generalSettings;
    input::GeneralInputParser parser{generalSettings};
    const auto                funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("random_seed"));
    const auto& parseFunc = funcMap.at("random_seed");

    std::vector<std::string> lineElements = {"random_seed", "=", "0"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), true);
    EXPECT_EQ(generalSettings.get_randomSeed(), 0);
    generalSettings = GeneralSettings{};

    _clearParser(parser);

    lineElements = {"random_seed", "=", "+73"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), true);
    EXPECT_EQ(generalSettings.get_randomSeed(), 73);
    generalSettings = GeneralSettings{};

    _clearParser(parser);

    lineElements = {"random_seed", "=", std::to_string(UINT32_MAX)};
    parseFunc(lineElements, 0);
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), true);
    EXPECT_EQ(generalSettings.get_randomSeed(), UINT32_MAX);
    generalSettings = GeneralSettings{};

    _clearParser(parser);

    lineElements = {
        "random_seed",
        "=",
        std::to_string(static_cast<std::int64_t>(UINT32_MAX) + 1)
    };
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"4294967296\" for key \"random_seed\" at line 0 in "
        "input file: failed validation with message Value must be between 0 "
        "and 4294967295"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);

    _clearParser(parser);

    lineElements = {"random_seed", "=", "-1"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"-1\" for key \"random_seed\" at line 0 in input file. "
        "Value must be a positive integer"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);

    _clearParser(parser);

    lineElements = {"random_seed", "=", "seed"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"seed\" for key \"random_seed\" at line 0 in input "
        "file. "
        "Value must be a positive integer"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);

    _clearParser(parser);

    lineElements = {"random_seed", "=", "3.14159"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"3.14159\" for key \"random_seed\" at line 0 in input "
        "file. "
        "Value must be a positive integer"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);

    _clearParser(parser);

    lineElements = {"random_seed", "=", "1e3"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"1e3\" for key \"random_seed\" at line 0 in input "
        "file. "
        "Value must be a positive integer"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);

    _clearParser(parser);

    lineElements = {"random_seed", "=", "+"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"+\" for key \"random_seed\" at line 0 in input file. "
        "Value must be a positive integer"
    );
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), false);
}

TEST_F(TestInputFileReader, parseCVKey)
{
    GeneralSettings generalSettings;
    EXPECT_EQ(generalSettings.get_cvsActivated(), false);

    input::GeneralInputParser parser{generalSettings};
    const auto                funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("enhanced-sampling"));
    const auto& parseFunc = funcMap.at("enhanced-sampling");

    std::vector<std::string> lineElements;

    lineElements = {"cv", "=", "true"};
    EXPECT_NO_THROW(parseFunc(lineElements, 0));
    EXPECT_EQ(generalSettings.get_cvsActivated(), true);

    _clearParser(parser);

    lineElements = {"cv", "=", "false"};
    EXPECT_NO_THROW(parseFunc(lineElements, 0));
    EXPECT_EQ(generalSettings.get_cvsActivated(), false);
}
