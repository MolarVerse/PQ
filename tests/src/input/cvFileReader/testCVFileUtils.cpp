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
#include <unordered_map>
#include <variant>
#include <vector>

#include "exceptions.hpp"
#include "input/cvFileReader/utils.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"

using StringMap = std::unordered_map<std::string, std::string>;

/**
 * @brief nothing to parse gives an empty map
 */
TEST(TestCVFileUtils, parseKeyValueLineOfNothing)
{
    EXPECT_TRUE(input::cv::parseKeyValueLine({}, 1).empty());
}

/**
 * @brief the keys are made lower case, the values are kept as they are
 */
TEST(TestCVFileUtils, parseKeyValueLine)
{
    const auto result =
        input::cv::parseKeyValueLine({"atoms=1,2", "K=3", "Label=Bond"}, 7);

    EXPECT_EQ(
        result,
        (StringMap{{"atoms", "1,2"}, {"k", "3"}, {"label", "Bond"}})
    );
}

/**
 * @brief dashes in a key are replaced like in the keys of the input file
 */
TEST(TestCVFileUtils, parseKeyValueLineWithDashes)
{
    const auto result = input::cv::parseKeyValueLine({"My-Key=1"}, 1);

    EXPECT_EQ(result, (StringMap{{"my_key", "1"}}));
}

/**
 * @brief only the first equals sign separates the key from the value, and
 * the value may be empty
 */
TEST(TestCVFileUtils, parseKeyValueLineSplitsAtTheFirstEquals)
{
    EXPECT_EQ(
        input::cv::parseKeyValueLine({"expression=a=b=c"}, 1),
        (StringMap{{"expression", "a=b=c"}})
    );
    EXPECT_EQ(
        input::cv::parseKeyValueLine({"empty="}, 1),
        (StringMap{{"empty", ""}})
    );
}

/**
 * @brief an element without an equals sign is refused
 */
TEST(TestCVFileUtils, parseKeyValueLineWithoutEquals)
{
    EXPECT_THROW_MSG(
        input::cv::parseKeyValueLine({"atoms=1,2", "atoms"}, 4),
        exc::CVFileException,
        "Invalid key-value pair 'atoms' at line 4"
    );
}

/**
 * @brief an element without a key is refused
 */
TEST(TestCVFileUtils, parseKeyValueLineWithEmptyKey)
{
    EXPECT_THROW_MSG(
        input::cv::parseKeyValueLine({"=1,2"}, 9),
        exc::CVFileException,
        "Empty key in key-value pair '=1,2' at line 9"
    );
}

/**
 * @brief a key that is given twice is refused, also if the case differs
 */
TEST(TestCVFileUtils, parseKeyValueLineWithDuplicateKey)
{
    EXPECT_THROW_MSG(
        input::cv::parseKeyValueLine({"k=1", "k=2"}, 3),
        exc::CVFileException,
        "Duplicate key 'k' in key-value pair 'k=2' at line 3"
    );
    EXPECT_THROW_MSG(
        input::cv::parseKeyValueLine({"k=1", "K=2"}, 3),
        exc::CVFileException,
        "Duplicate key 'k' in key-value pair 'K=2' at line 3"
    );
}

/**
 * @brief the raw bias spec manager keeps the specs in the order they were
 * added
 */
TEST(TestCVFileUtils, rawBiasSpecManager)
{
    input::cv::RawBiasSpecManager manager;

    EXPECT_TRUE(manager.getSpecs().empty());

    manager.add(
        input::cv::RawHarmonicSpec{
            .cv         = CVLabel("a"),
            .target     = 1.5,
            .k          = 10.0,
            .lineNumber = 3
        }
    );
    manager.add(
        input::cv::RawHarmonicSpec{
            .cv         = CVLabel("b"),
            .target     = 90.0,
            .k          = 5.0,
            .lineNumber = 4
        }
    );

    ASSERT_EQ(manager.getSpecs().size(), 2);

    const auto &first =
        std::get<input::cv::RawHarmonicSpec>(manager.getSpecs()[0]);
    const auto &second =
        std::get<input::cv::RawHarmonicSpec>(manager.getSpecs()[1]);

    EXPECT_EQ(first.cv, CVLabel("a"));
    EXPECT_DOUBLE_EQ(first.target, 1.5);
    EXPECT_DOUBLE_EQ(first.k, 10.0);
    EXPECT_EQ(first.lineNumber, 3);
    EXPECT_EQ(second.cv, CVLabel("b"));
    EXPECT_EQ(second.lineNumber, 4);
}
