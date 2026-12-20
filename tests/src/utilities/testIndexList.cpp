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

#include "indexSelection.hpp"

using Indices = std::vector<int>;

namespace
{
    constexpr auto HUGE_NUMBER = "99999999999999999999";
}   // namespace

/**
 * @brief single indices and lists of indices are parsed in the given order
 */
TEST(TestIndexList, indexLists)
{
    const auto single = utilities::parseIndexListNoPython("7");
    EXPECT_EQ(single.indices, Indices({7}));
    EXPECT_EQ(single.error, SelectionError::None);

    const auto list = utilities::parseIndexListNoPython("1,2,3");
    EXPECT_EQ(list.indices, Indices({1, 2, 3}));
    EXPECT_EQ(list.error, SelectionError::None);

    // the order is kept, as the order of the atoms of a CV matters, and
    // repeated indices are not removed
    const auto unordered = utilities::parseIndexListNoPython("5,1,5,3");
    EXPECT_EQ(unordered.indices, Indices({5, 1, 5, 3}));
    EXPECT_EQ(unordered.error, SelectionError::None);

    const auto zero = utilities::parseIndexListNoPython("0,12");
    EXPECT_EQ(zero.indices, Indices({0, 12}));
}

/**
 * @brief ranges are inclusive on both ends and can be mixed with indices
 */
TEST(TestIndexList, ranges)
{
    EXPECT_EQ(
        utilities::parseIndexListNoPython("5-7").indices,
        Indices({5, 6, 7})
    );
    EXPECT_EQ(utilities::parseIndexListNoPython("4-4").indices, Indices({4}));
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1,3-5,9").indices,
        Indices({1, 3, 4, 5, 9})
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("8-9,2-3").indices,
        Indices({8, 9, 2, 3})
    );
    // ranges that overlap are not merged
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1-3,2-4").indices,
        Indices({1, 2, 3, 2, 3, 4})
    );
}

/**
 * @brief blanks around an index or a range are ignored
 */
TEST(TestIndexList, whitespace)
{
    EXPECT_EQ(
        utilities::parseIndexListNoPython(" 1 , 2 ,3 ").indices,
        Indices({1, 2, 3})
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("  4 - 6 ").indices,
        Indices({4, 5, 6})
    );
}

/**
 * @brief a trailing comma does not add an index
 */
TEST(TestIndexList, trailingComma)
{
    const auto result = utilities::parseIndexListNoPython("1,2,");

    EXPECT_EQ(result.indices, Indices({1, 2}));
    EXPECT_EQ(result.error, SelectionError::None);
}

/**
 * @brief a successful selection carries no expression and no error
 */
TEST(TestIndexList, successHasNoExpression)
{
    const auto result = utilities::parseIndexListNoPython("1,2");

    EXPECT_FALSE(result.expression.has_value());
    EXPECT_EQ(result.error, SelectionError::None);
}

/**
 * @brief an empty expression selects nothing and is an error
 */
TEST(TestIndexList, emptyExpression)
{
    const auto result = utilities::parseIndexListNoPython("");

    EXPECT_TRUE(result.indices.empty());
    EXPECT_EQ(result.error, SelectionError::EmptySelection);
    EXPECT_EQ(result.expression, std::string(""));
}

/**
 * @brief a range from a larger to a smaller number is refused, and the
 * rest of the expression is not parsed
 */
TEST(TestIndexList, reversedRange)
{
    const auto onlyRange = utilities::parseIndexListNoPython("5-3");

    EXPECT_TRUE(onlyRange.indices.empty());
    EXPECT_EQ(onlyRange.error, SelectionError::EndIndexBeforeStartIndex);

    const auto withOthers = utilities::parseIndexListNoPython("5-3,9");
    EXPECT_TRUE(withOthers.indices.empty());
    EXPECT_EQ(withOthers.error, SelectionError::EndIndexBeforeStartIndex);

    // a range of one number is fine
    EXPECT_EQ(utilities::parseIndexListNoPython("4-4").indices, Indices({4}));
}

/**
 * @brief items that are not integers are refused, with the part that is wrong
 * named by the error and the whole expression returned
 */
TEST(TestIndexList, invalidItems)
{
    for (const auto *expression : {"a", "1,a", ",", "1,,2", "   ", "x-3"})
    {
        const auto result = utilities::parseIndexListNoPython(expression);

        EXPECT_TRUE(result.indices.empty()) << expression;
        EXPECT_EQ(result.expression, std::string(expression)) << expression;
        EXPECT_NE(result.error, SelectionError::None) << expression;
    }

    EXPECT_EQ(
        utilities::parseIndexListNoPython("a").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1,,2").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("x-3").error,
        SelectionError::InvalidStartIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("-3").error,
        SelectionError::InvalidStartIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("3-y").error,
        SelectionError::InvalidEndIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("3-").error,
        SelectionError::InvalidEndIndex
    );
}

/**
 * @brief numbers that do not fit into an int are refused
 */
TEST(TestIndexList, numbersOutOfRange)
{
    EXPECT_EQ(
        utilities::parseIndexListNoPython(HUGE_NUMBER).error,
        SelectionError::OutOfRangeAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython(std::string(HUGE_NUMBER) + "-5")
            .error,
        SelectionError::OutOfRangeStartIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("5-" + std::string(HUGE_NUMBER))
            .error,
        SelectionError::OutOfRangeEndIndex
    );
}

/**
 * @brief a list that is made of numbers, commas and dashes is parsed without
 * any help of Python, the same way as the function without Python
 */
TEST(TestIndexList, parseIndexListOfNumbers)
{
    const auto result = utilities::parseIndexList("1,3-5,9");

    EXPECT_EQ(result.indices, Indices({1, 3, 4, 5, 9}));
    EXPECT_EQ(result.error, SelectionError::None);
    EXPECT_FALSE(result.expression.has_value());

    EXPECT_EQ(utilities::parseIndexList("3,1,3").indices, Indices({3, 1, 3}));
    EXPECT_EQ(utilities::parseIndexList("12").indices, Indices({12}));
}

/**
 * @brief the full parser reports the same errors as the parser without Python
 * for lists of numbers
 */
TEST(TestIndexList, parseIndexListErrors)
{
    EXPECT_EQ(
        utilities::parseIndexList("3-").error,
        SelectionError::InvalidEndIndex
    );
    EXPECT_EQ(
        utilities::parseIndexList("-3").error,
        SelectionError::InvalidStartIndex
    );
    EXPECT_EQ(
        utilities::parseIndexList("1,,2").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexList(HUGE_NUMBER).error,
        SelectionError::OutOfRangeAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexList("5-3").error,
        SelectionError::EndIndexBeforeStartIndex
    );
}

/**
 * @brief an empty expression selects nothing, like in the parser without
 * Python (a default for a key is the business of the caller)
 */
TEST(TestIndexList, parseIndexListOfAnEmptyExpression)
{
    const auto result = utilities::parseIndexList("");

    EXPECT_TRUE(result.indices.empty());
    EXPECT_EQ(result.error, SelectionError::EmptySelection);
    EXPECT_EQ(result.expression, std::string(""));
}

/**
 * @brief characters behind a number are an error and are not ignored: a
 * range has exactly two ends, and an index is one whole integer
 */
TEST(TestIndexList, trailingCharactersAreRefused)
{
    // "2-3" is not an integer: the range 1-2-3 is not the range 1-2
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1-2-3").error,
        SelectionError::InvalidEndIndex
    );
    EXPECT_EQ(
        utilities::parseIndexList("1-2-3").error,
        SelectionError::InvalidEndIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1-2x").error,
        SelectionError::InvalidEndIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1x-2").error,
        SelectionError::InvalidStartIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("12abc").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1.5").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1 2").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("+3").error,
        SelectionError::InvalidAtomIndex
    );
    EXPECT_EQ(
        utilities::parseIndexListNoPython("1,2,3x").error,
        SelectionError::InvalidAtomIndex
    );

    // and nothing of the list is kept
    EXPECT_TRUE(utilities::parseIndexListNoPython("1,2,3x").indices.empty());
}

/**
 * @brief an expression with other characters than digits, commas and dashes
 * (also blanks) is left to the selection grammar of Python: without Python
 * bindings this is an error, with them the expression is kept for later
 */
TEST(TestIndexList, parseIndexListOfAnExpression)
{
    for (const auto *expression : {"molecule 1", "1, 2", "O*", "1;2", "1.5"})
    {
        const auto result = utilities::parseIndexList(expression);

        EXPECT_TRUE(result.indices.empty()) << expression;
        ASSERT_TRUE(result.expression.has_value()) << expression;
        EXPECT_EQ(*result.expression, std::string(expression));

        // either the build has no Python (error) or the expression is
        // resolved later (no error)
        EXPECT_TRUE(
            result.error == SelectionError::NeedsPython ||
            result.error == SelectionError::None
        ) << expression;
    }
}

/**
 * @brief every error has a description; the one for the missing Python
 * bindings repeats the expression
 */
TEST(TestIndexList, describeSelectionError)
{
    EXPECT_EQ(
        utilities::describeSelectionError(
            SelectionError::InvalidStartIndex,
            "x"
        ),
        "The start index of the selection is invalid. Must be a valid "
        "integer."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(
            SelectionError::OutOfRangeStartIndex,
            "x"
        ),
        "The start index of the selection is out of range."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(SelectionError::InvalidEndIndex, "x"),
        "The end index of the selection is invalid. Must be a valid integer."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(
            SelectionError::OutOfRangeEndIndex,
            "x"
        ),
        "The end index of the selection is out of range."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(
            SelectionError::InvalidAtomIndex,
            "x"
        ),
        "An atom index in the selection is invalid. Must be a valid integer."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(
            SelectionError::OutOfRangeAtomIndex,
            "x"
        ),
        "An atom index in the selection is out of range."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(SelectionError::EmptySelection, "x"),
        "The selection is empty."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(SelectionError::Unknown, "x"),
        "Unknown selection error."
    );
    EXPECT_EQ(
        utilities::describeSelectionError(SelectionError::None, "x"),
        "Unknown selection error."
    );

    const auto needsPython = utilities::describeSelectionError(
        SelectionError::NeedsPython,
        "molecule 1"
    );
    EXPECT_NE(
        needsPython.find("The value molecule 1 contains characters"),
        std::string::npos
    );
    EXPECT_NE(needsPython.find("Python bindings"), std::string::npos);
}
