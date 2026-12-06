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

#include "selection.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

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
        std::vector<int> selectionVec;

        if (expression.empty())
            return SelectionTag{.indices = {0}};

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

        size_t pos = 0;
        while (pos < expression.size())
        {
            size_t nextPos = expression.find(',', pos);
            if (nextPos == std::string::npos)
                nextPos = expression.size();

            auto atomIndexStr =
                std::string_view(expression).substr(pos, nextPos - pos);

            // remove all whitespaces from the atom index string
            atomIndexStr.remove_prefix(
                std::min(
                    atomIndexStr.find_first_not_of(' '),
                    atomIndexStr.size()
                )
            );
            const auto min = std::min(
                atomIndexStr.find_last_not_of(' ') + 1,
                atomIndexStr.size()
            );
            atomIndexStr.remove_suffix(atomIndexStr.size() - min);

            // check if the atom index string is a range of indices
            size_t rangePos = atomIndexStr.find('-');
            if (rangePos != std::string::npos)
            {
                const auto startString = atomIndexStr.substr(0, rangePos);
                const auto endString   = atomIndexStr.substr(rangePos + 1);

                int start = -1;
                int end   = -1;

                try
                {
                    start = std::stoi(std::string(startString));
                }
                catch (const std::invalid_argument &)
                {
                    return {
                        .indices{},
                        .error      = SelectionError::InvalidStartIndex,
                        .expression = std::string(expression)
                    };
                }
                catch (const std::out_of_range &)
                {
                    return {
                        .indices{},
                        .error      = SelectionError::OutOfRangeStartIndex,
                        .expression = std::string(expression)
                    };
                }
                catch (const std::exception &)
                {
                    // unknown exception occurred while parsing start index
                    return {
                        .indices{},
                        .error      = SelectionError::Unknown,
                        .expression = std::string(expression)
                    };
                }

                try
                {
                    end = std::stoi(std::string(endString));
                }
                catch (const std::invalid_argument &)
                {
                    return {
                        .indices{},
                        .error      = SelectionError::InvalidEndIndex,
                        .expression = std::string(expression)
                    };
                }
                catch (const std::out_of_range &)
                {
                    return {
                        .indices{},
                        .error      = SelectionError::OutOfRangeEndIndex,
                        .expression = std::string(expression)
                    };
                }
                catch (const std::exception &)
                {
                    // unknown exception occurred while parsing end index
                    return {
                        .indices{},
                        .error      = SelectionError::Unknown,
                        .expression = std::string(expression)
                    };
                }

                for (int i = start; i <= end; ++i) selectionVec.push_back(i);

                pos = nextPos + 1;
                continue;
            }

            try
            {
                selectionVec.push_back(std::stoi(std::string(atomIndexStr)));
            }
            catch (const std::invalid_argument &)
            {
                return {
                    .indices{},
                    .error      = SelectionError::InvalidAtomIndex,
                    .expression = std::string(expression)
                };
            }
            catch (const std::out_of_range &)
            {
                return {
                    .indices{},
                    .error      = SelectionError::OutOfRangeAtomIndex,
                    .expression = std::string(expression)
                };
            }
            pos = nextPos + 1;
        }

        // check if the selection vector is empty
        if (selectionVec.empty())
        {
            return {
                .indices{},
                .error      = SelectionError::EmptySelection,
                .expression = std::string(expression)
            };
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
            case SelectionError::Unknown:
            case SelectionError::None: return "Unknown selection error.";
        }

        std::unreachable();
    }

}   // namespace utilities
