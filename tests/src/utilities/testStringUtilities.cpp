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

#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <mstd/file.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "exceptions.hpp"
#include "gmock/gmock.h"
#include "stringUtilities.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief removeComments test by comment character
 *
 */
TEST(TestStringUtilities, removeComments)
{
    std::string line        = "test;test";
    std::string commentChar = ";";
    std::string result      = "test";
    EXPECT_EQ(result, utilities::removeComments(line, commentChar));

    std::string line2 = ";test";
    EXPECT_TRUE(utilities::removeComments(line2, commentChar).empty());
}

/**
 * @brief getLineCommands separated by semicolon
 *
 */
TEST(TestStringUtilities, getLineCommands)
{
    std::string line2 = "test";
    EXPECT_THROW_MSG(
        utilities::getLineCommands(line2, 0),
        exc::InputFileException,
        "Missing semicolon in input file at line 0"
    );
    const auto *line = "nstep = 1";
    ASSERT_THROW_MSG(
        utilities::getLineCommands(line, 1),
        exc::InputFileException,
        "Missing semicolon in input file at line 1"
    );

    line = "nstep = 1;";
    ASSERT_THAT(
        utilities::getLineCommands(line, 1),
        testing::ElementsAre("nstep = 1")
    );

    line = "nstep = 1; nstep = 2";
    ASSERT_THROW_MSG(
        utilities::getLineCommands(line, 2),
        exc::InputFileException,
        "Missing semicolon in input file at line 2"
    );

    line = "nstep = 1; nstep = 2;";
    ASSERT_THAT(
        utilities::getLineCommands(line, 2),
        testing::ElementsAre("nstep = 1", " nstep = 2")
    );
}

/**
 * @brief test splitString by whitespace
 *
 */
TEST(TestStringUtilities, splitString)
{
    std::string line = "test test2";
    EXPECT_EQ(2, utilities::splitString(line).size());
    EXPECT_EQ("test", utilities::splitString(line)[0]);
    EXPECT_EQ("test2", utilities::splitString(line)[1]);
}

/**
 * @brief test toLowerCopy function
 *
 */
TEST(TestStringUtilities, toLowerCopy)
{
    std::string line = "TEST";
    EXPECT_EQ("test", utilities::toLowerCopy(line));
}

/**
 * @brief test toLowerAndReplaceDashesCopy function
 *
 */
TEST(TestStringUtilities, toLowerAndReplaceDashesCopy)
{
    std::string line = "TE-S--T";
    EXPECT_EQ("te_s__t", utilities::toLowerAndReplaceDashesCopy(line));
}

/**
 * @brief test keywordToBool function
 *
 */
TEST(TestStringUtilities, keywordToBool)
{
    std::vector<std::string> line = {"keyword", "=", "oN"};
    EXPECT_TRUE(utilities::keywordToBool(line));

    line = {"keyword", "=", "YES"};
    EXPECT_TRUE(utilities::keywordToBool(line));

    line = {"keyword", "=", "TrUe"};
    EXPECT_TRUE(utilities::keywordToBool(line));

    line = {"keyword", "=", "oFf"};
    EXPECT_FALSE(utilities::keywordToBool(line));

    line = {"keyword", "=", "no"};
    EXPECT_FALSE(utilities::keywordToBool(line));

    line = {"keyword", "=", "FaLsE"};
    EXPECT_FALSE(utilities::keywordToBool(line));

    line = {"keyword", "=", "notABool"};
    ASSERT_THROW_MSG(
        utilities::keywordToBool(line),
        exc::InputFileException,
        "Invalid boolean option \"notABool\" for keyword \"keyword\" in "
        "input file.\n"
        "Possible values are: on, yes, true, off, no, false."
    );
}

/**
 * @brief test firstLetterToUpperCaseCopy function
 *
 */
TEST(TestStringUtilities, firstLetterToUpperCaseCopy)
{
    std::string line = "TEST";
    EXPECT_EQ("Test", utilities::firstLetterToUpperCaseCopy(line));

    line = "test";
    EXPECT_EQ("Test", utilities::firstLetterToUpperCaseCopy(line));
}

TEST(TestStringUtilities, shellQuote)
{
    EXPECT_EQ("''", utilities::shellQuote(""));
    EXPECT_EQ("'path with spaces'", utilities::shellQuote("path with spaces"));
    EXPECT_EQ(
        "'a'\"'\"'b; touch nope'",
        utilities::shellQuote("a'b; touch nope")
    );
}

/**
 * @brief test check if file exists
 *
 */
TEST(TestStringUtilities, fileExists)
{
    std::string   file      = "testFile.txt";
    std::string   directory = "testDirectory";
    std::ofstream out(file);
    out.close();
    std::filesystem::create_directory(directory);
    EXPECT_TRUE(mstd::File(file).exists());
    EXPECT_FALSE(mstd::File("testFile2.txt").exists());
    EXPECT_FALSE(mstd::File(directory).exists());
    std::filesystem::remove(file);
    std::filesystem::remove(directory);
}

/**
 * @brief test stringToUintFast32t function
 *
 */
TEST(TestStringUtilities, stringToUintFast32t)
{
    std::string str = "0";
    EXPECT_EQ(0, utilities::stringToUintFast32t(str));

    str = "+43";
    EXPECT_EQ(43, utilities::stringToUintFast32t(str));

    str = std::to_string(UINT32_MAX);
    EXPECT_EQ(UINT32_MAX, utilities::stringToUintFast32t(str));

    constexpr auto maxValue = UINT32_MAX;

    str = std::to_string(static_cast<std::int64_t>(UINT32_MAX) + 1);
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::out_of_range,
        std::format(
            "The number has to be an integer between \"0\" and \"{}\" "
            "(inclusive)",
            maxValue
        )
    );

    str = "-1";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::out_of_range,
        std::format(
            "The number has to be an integer between \"0\" and \"{}\" "
            "(inclusive)",
            maxValue
        )
    );

    str = "text";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("String \"{}\" is not a valid unsigned integer", str)
    );

    str = "3.14159";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("String \"{}\" is not a valid unsigned integer", str)
    );

    str = "1e3";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("String \"{}\" is not a valid unsigned integer", str)
    );

    str = "+";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("String \"{}\" is not a valid unsigned integer", str)
    );

    str = "-";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("String \"{}\" is not a valid unsigned integer", str)
    );

    str = "";
    EXPECT_THROW_MSG(
        utilities::stringToUintFast32t(str),
        std::invalid_argument,
        std::format("Cannot convert empty string to unsigned integer", str)
    );
}

/**
 * @brief test stringToFiniteSizeT function
 *
 */
TEST(TestStringUtilities, stringToFiniteSizeT)
{
    EXPECT_EQ(0, utilities::stringToFiniteSizeT("0"));
    EXPECT_EQ(0, utilities::stringToFiniteSizeT("-0"));
    EXPECT_EQ(43, utilities::stringToFiniteSizeT("+43"));
    EXPECT_EQ(
        std::numeric_limits<size_t>::max(),
        utilities::stringToFiniteSizeT(
            std::to_string(std::numeric_limits<size_t>::max())
        )
    );

    const auto rangeMessage = std::format(
        "The number has to be an integer between \"0\" and \"{}\" "
        "(inclusive)",
        std::numeric_limits<size_t>::max()
    );

    EXPECT_THROW_MSG(
        utilities::stringToFiniteSizeT("-1"),
        std::out_of_range,
        rangeMessage
    );

    // one above the maximum of size_t
    EXPECT_THROW_MSG(
        utilities::stringToFiniteSizeT("18446744073709551616"),
        std::out_of_range,
        rangeMessage
    );

    for (const std::string str : {"text", "3.14159", "1e3", "+", "-"})
    {
        EXPECT_THROW_MSG(
            utilities::stringToFiniteSizeT(str),
            std::invalid_argument,
            std::format("String \"{}\" is not a valid size_t", str)
        );
    }

    EXPECT_THROW_MSG(
        utilities::stringToFiniteSizeT(""),
        std::invalid_argument,
        "Cannot convert empty string to size_t"
    );
}

/**
 * @brief test stringToInt function
 *
 */
TEST(TestStringUtilities, stringToInt)
{
    EXPECT_EQ(0, utilities::stringToInt("0"));
    EXPECT_EQ(43, utilities::stringToInt("+43"));
    EXPECT_EQ(-43, utilities::stringToInt("-43"));
    EXPECT_EQ(INT_MAX, utilities::stringToInt(std::to_string(INT_MAX)));
    EXPECT_EQ(INT_MIN, utilities::stringToInt(std::to_string(INT_MIN)));

    for (const std::string invalid : {"", "3.14", "12steps", "1e3"})
        EXPECT_THROW_MSG(
            utilities::stringToInt(invalid),
            std::invalid_argument,
            std::format("Invalid integer value '{}' encountered", invalid)
        );

    const auto outOfRange =
        std::to_string(static_cast<std::int64_t>(INT_MAX) + 1);
    EXPECT_THROW_MSG(
        utilities::stringToInt(outOfRange),
        std::out_of_range,
        std::format(
            "Integer value '{}' exceeds the representable range for an int",
            outOfRange
        )
    );
}

/**
 * @brief test stringToFiniteDouble function
 *
 */
TEST(TestStringUtilities, stringToFiniteDouble)
{
    std::string str = "0";
    EXPECT_EQ(0, utilities::stringToFiniteDouble(str));

    str = "+3.14159";
    EXPECT_EQ(3.14159, utilities::stringToFiniteDouble(str));

    str = "-6.022e23";
    EXPECT_EQ(-6.022e23, utilities::stringToFiniteDouble(str));

    constexpr auto maxValue = DBL_MAX;

    str = std::to_string(maxValue);
    EXPECT_EQ(maxValue, utilities::stringToFiniteDouble(str));

    str = std::to_string(-maxValue);
    EXPECT_EQ(-maxValue, utilities::stringToFiniteDouble(str));

    str = "abc";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::invalid_argument,
        std::format("Invalid floating-point value '{}' encountered", str)
    );

    str = "1.5fs";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::invalid_argument,
        std::format("Invalid floating-point value '{}' encountered", str)
    );

    str = "-nan";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::invalid_argument,
        std::format("Invalid floating-point value '{}' encountered", str)
    );

    str = "Inf";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::invalid_argument,
        std::format("Invalid floating-point value '{}' encountered", str)
    );

    str = "-infinity";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::invalid_argument,
        std::format("Invalid floating-point value '{}' encountered", str)
    );

    str = "1.23456789e10000";
    EXPECT_THROW_MSG(
        utilities::stringToFiniteDouble(str),
        std::out_of_range,
        std::format(
            "Floating-point value '{}' exceeds the representable range for a "
            "double",
            str
        )
    );
}

/**
 * @brief an unordered map is written as "key: value" pairs separated by commas
 */
TEST(TestStringUtilities, toStringOfAnUnorderedMap)
{
    const std::unordered_map<std::string, std::string> empty;
    EXPECT_EQ(utilities::toString(empty), "");

    const std::unordered_map<std::string, std::string> single{{"atoms", "1,2"}};
    EXPECT_EQ(utilities::toString(single), "atoms: 1,2");

    const std::unordered_map<std::string, double> number{{"k", 2.5}};
    EXPECT_EQ(utilities::toString(number), "k: 2.5");
}

/**
 * @brief the order of an unordered map is not defined: every pair appears once
 * and the pairs are separated by ", "
 */
TEST(TestStringUtilities, toStringOfAnUnorderedMapWithSeveralPairs)
{
    const std::unordered_map<std::string, std::string> pairs{
        {"first", "1"},
        {"second", "2"}
    };

    const auto text = utilities::toString(pairs);

    EXPECT_TRUE(text == "first: 1, second: 2" || text == "second: 2, first: 1")
        << text;
}
