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
 * @brief every member type in the order it was added, keys escaped
 *
 */
TEST(TestJsonObject, writesMembersInOrder)
{
    out::json::JsonObject inner;
    inner.addString("name", R"(a"b\c)");

    const std::vector<std::size_t>           shape{1, 2};
    const std::vector<std::size_t>           empty;
    const std::vector<std::string>           names{"O", "H"};
    const std::vector<double>                numbers{0.5, -2.0};
    const std::array                         pbc{true, false};
    const std::vector<out::json::JsonObject> objects{inner, {}};

    out::json::JsonObject object;
    object.addInteger("count", 3);
    object.addList<std::size_t>("shape", shape);
    object.addList<std::size_t>("empty", empty);
    object.addList<std::string>("names", names);
    object.addList<double>("numbers", numbers);
    object.addNumber("energy", -1.5);
    object.addBool("yes", true);
    object.addBool("no", false);
    object.addList<bool>("pbc", pbc);
    object.addObject(R"(in"ner)", inner);
    object.addList<out::json::JsonObject>("list", objects);

    EXPECT_EQ(
        object.str(),
        R"({"count": 3, "shape": [1, 2], "empty": [], "names": ["O", "H"], )"
        R"("numbers": [5e-01, -2e+00], "energy": -1.5e+00, "yes": true, )"
        R"("no": false, "pbc": [true, false], "in\"ner": {"name": "a\"b\\c"}, )"
        R"("list": [{"name": "a\"b\\c"}, {}]})"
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
