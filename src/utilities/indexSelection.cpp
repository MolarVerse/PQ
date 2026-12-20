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

#include "indexSelection.hpp"

#include <charconv>
#include <cstdint>
#include <format>
#include <string_view>
#include <system_error>
#include <utility>

namespace
{
    enum class IntResult : std::uint8_t
    {
        Valid,
        Invalid,
        OutOfRange
    };

    /**
     * @brief removes the blanks at both ends of a string
     */
    std::string_view trimBlanks(std::string_view text)
    {
        const auto first = text.find_first_not_of(' ');
        if (first == std::string_view::npos)
        {
            return {};
        }

        return text.substr(first, text.find_last_not_of(' ') + 1 - first);
    }

    /**
     * @brief converts a whole string to an int; trailing characters (as in
     * "2-3" or "12abc") make it invalid, unlike std::stoi
     */
    IntResult toInt(std::string_view text, int &value)
    {
        const auto *first = text.data();
        const auto *last  = text.data() + text.size();

        const auto [end, error] = std::from_chars(first, last, value);

        if (error == std::errc::result_out_of_range)
        {
            return IntResult::OutOfRange;
        }
        if (error != std::errc{} || end != last)
        {
            return IntResult::Invalid;
        }

        return IntResult::Valid;
    }
}   // namespace

namespace utilities
{
    /**
     * @brief Parses a list of atom indices from a string expression.
     *
     * This function interprets the given expression as a list of atom indices,
     * which may include individual indices or ranges (e.g., "1,2,5-7").
     * It returns a SelectionTag containing the parsed indices, any errors
     * encountered during parsing, and the original expression.
     *
     * @param expression The string expression representing the atom indices.
     * @return A SelectionTag containing the parsed indices and any parsing
     * errors.
     */
    SelectionTag parseIndexList(const std::string &expression)
    {
        auto needsPython = false;
        if (expression.find_first_not_of("0123456789,-") != std::string::npos)
            needsPython = true;

#ifdef PYTHON_ENABLED
        // the start and moldescriptor files might not be parsed yet, so the
        // expression is resolved later in Settings::finalize()
        if (needsPython)
            return SelectionTag{
                .indices    = {},
                .expression = std::string(expression)
            };
#else

        // check if string contains any characters that are not digits or commas
        if (needsPython)
        {
            return SelectionTag{
                .indices    = {},
                .error      = SelectionError::NeedsPython,
                .expression = std::string(expression)
            };
        }
#endif

        return parseIndexListNoPython(expression);
    }

    /**
     * @brief Parses a list of atom indices from a string expression without
     * using Python.
     *
     * This function interprets the given expression as a list of atom indices,
     * which may include individual indices or ranges (e.g., "1,2,5-7").
     * It returns a SelectionTag containing the parsed indices, any errors
     * encountered during parsing, and the original expression.
     *
     * @param expression The string expression representing the atom indices.
     * @return A SelectionTag containing the parsed indices and any parsing
     * errors.
     */
    SelectionTag parseIndexListNoPython(const std::string &expression)
    {
        std::vector<int> selectionVec;

        const auto fail = [&expression](SelectionError error)
        {
            return SelectionTag{
                .indices    = {},
                .error      = error,
                .expression = std::string(expression)
            };
        };

        size_t pos = 0;
        while (pos < expression.size())
        {
            size_t nextPos = expression.find(',', pos);
            if (nextPos == std::string::npos)
            {
                nextPos = expression.size();
            }

            const auto atomIndexStr = trimBlanks(
                std::string_view(expression).substr(pos, nextPos - pos)
            );

            // check if the atom index string is a range of indices
            const size_t rangePos = atomIndexStr.find('-');
            if (rangePos != std::string_view::npos)
            {
                int start = 0;
                int end   = 0;

                switch (
                    toInt(trimBlanks(atomIndexStr.substr(0, rangePos)), start)
                )
                {
                    case IntResult::Valid: break;
                    case IntResult::Invalid:
                        return fail(SelectionError::InvalidStartIndex);
                    case IntResult::OutOfRange:
                        return fail(SelectionError::OutOfRangeStartIndex);
                }

                switch (
                    toInt(trimBlanks(atomIndexStr.substr(rangePos + 1)), end)
                )
                {
                    case IntResult::Valid: break;
                    case IntResult::Invalid:
                        return fail(SelectionError::InvalidEndIndex);
                    case IntResult::OutOfRange:
                        return fail(SelectionError::OutOfRangeEndIndex);
                }

                if (end < start)
                    return fail(SelectionError::EndIndexBeforeStartIndex);

                for (int index = start; index <= end; ++index)
                {
                    selectionVec.push_back(index);
                }

                pos = nextPos + 1;
                continue;
            }

            int atomIndex = 0;
            switch (toInt(atomIndexStr, atomIndex))
            {
                case IntResult::Valid: break;
                case IntResult::Invalid:
                    return fail(SelectionError::InvalidAtomIndex);
                case IntResult::OutOfRange:
                    return fail(SelectionError::OutOfRangeAtomIndex);
            }
            selectionVec.push_back(atomIndex);

            pos = nextPos + 1;
        }

        // check if the selection vector is empty
        if (selectionVec.empty())
        {
            return fail(SelectionError::EmptySelection);
        }

        return {
            .indices = selectionVec,
            .error   = SelectionError::None,
        };
    }

    std::string describeSelectionError(
        SelectionError     selectionError,
        const std::string &rawExpression
    )
    {
        switch (selectionError)
        {
            case SelectionError::NeedsPython:
                return std::format(
                    "The value {} contains characters that are not "
                    "digits, \"-\" or commas. The current build of PQ was "
                    "compiled without Python bindings, so the string must be a "
                    "comma-separated list of integers, representing the atom "
                    "indices in the restart file that should be treated as the "
                    "desired key. In order to use the full selection parser "
                    "power of the PQAnalysis Python package, the PQ build must "
                    "be compiled with Python bindings.",
                    rawExpression
                );
            case SelectionError::InvalidStartIndex:
                return "The start index of the selection is invalid. Must be a "
                       "valid integer.";
            case SelectionError::OutOfRangeStartIndex:
                return "The start index of the selection is out of range.";
            case SelectionError::InvalidEndIndex:
                return "The end index of the selection is invalid. Must be a "
                       "valid integer.";
            case SelectionError::OutOfRangeEndIndex:
                return "The end index of the selection is out of range.";
            case SelectionError::InvalidAtomIndex:
                return "An atom index in the selection is invalid. Must be a "
                       "valid integer.";
            case SelectionError::OutOfRangeAtomIndex:
                return "An atom index in the selection is out of range.";
            case SelectionError::EmptySelection:
                return "The selection is empty.";
            case SelectionError::EndIndexBeforeStartIndex:
                return "The end index of the selection is before the start "
                       "index.";
            case SelectionError::Unknown:
            case SelectionError::None: return "Unknown selection error.";
        }

        std::unreachable();
    }

}   // namespace utilities
