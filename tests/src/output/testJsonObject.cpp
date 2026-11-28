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

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "jsonObject.hpp"
#include "textBuffer.hpp"

/**
 * @brief every member type in the order it was added
 *
 */
TEST(TestJsonObject, writesMembersInOrder)
{
    out::json::JsonObject inner;
    inner.addString("name", R"(a"b\c)");

    out::json::JsonObject object;
    object.addInteger("count", 3);
    object.addIntegers("shape", {1, 2});
    object.addIntegers("empty", {});
    object.addStrings("names", {"O", "H"});
    object.addNumber("energy", -1.5);
    object.addBool("yes", true);
    object.addBool("no", false);
    object.addBools("pbc", std::array{true, false});
    object.addObject("inner", inner);
    object.addObjects("list", {inner, out::json::JsonObject{}});

    EXPECT_EQ(
        object.str(),
        R"({"count": 3, "shape": [1, 2], "empty": [], "names": ["O", "H"], )"
        R"("energy": -1.5e+00, "yes": true, "no": false, "pbc": [true, false], )"
        R"("inner": {"name": "a\"b\\c"}, "list": [{"name": "a\"b\\c"}, {}]})"
    );
}

/**
 * @brief separators come only between members, also for 0 and 1 members
 *
 */
TEST(TestJsonObject, joinsMembers)
{
    out::json::JsonObject object;
    EXPECT_EQ(object.str(), "{}");

    object.addInteger("a", 1);
    EXPECT_EQ(object.str(), R"({"a": 1})");

    object.addInteger("b", 2);
    EXPECT_EQ(object.str(), R"({"a": 1, "b": 2})");
}

/**
 * @brief a 3x3 matrix is a list of its rows
 *
 */
TEST(TestJsonObject, writesMatrixByRows)
{
    const auto matrix = std::array{1.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.1};

    out::json::JsonObject object;
    object.addMatrix("cell", matrix);

    EXPECT_EQ(
        object.str(),
        R"({"cell": [[1e+00, 0e+00, 0e+00], [0e+00, 2.5e+00, 0e+00], [0e+00, 0e+00, 1e-01]]})"
    );
}

/**
 * @brief values as Python's json module reads them, also NaN and inf
 *
 */
TEST(TestJsonObject, putsValues)
{
    out::TextBuffer buffer;
    out::json::putString(buffer, R"(p"q\)");
    EXPECT_EQ(buffer.view(), R"("p\"q\\")");

    buffer.clear();
    out::json::putInteger(buffer, 42);
    EXPECT_EQ(buffer.view(), "42");

    buffer.clear();
    out::json::putBool(buffer, false);
    EXPECT_EQ(buffer.view(), "false");

    buffer.clear();
    out::json::putNumber(buffer, std::numeric_limits<double>::quiet_NaN());
    buffer.append(" ");
    out::json::putNumber(buffer, std::numeric_limits<double>::infinity());
    buffer.append(" ");
    out::json::putNumber(buffer, -std::numeric_limits<double>::infinity());
    buffer.append(" ");
    out::json::putNumber(buffer, 0.1);
    EXPECT_EQ(buffer.view(), "NaN Infinity -Infinity 1e-01");

    const std::vector<double> values{0.5};
    buffer.clear();
    out::json::putList(buffer, std::span<const double>{values});
    EXPECT_EQ(buffer.view(), "[5e-01]");

    out::json::JsonObject object;
    object.addValue("list", buffer);
    EXPECT_EQ(object.str(), R"({"list": [5e-01]})");
}
