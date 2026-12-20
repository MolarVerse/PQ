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

#ifndef UTILITIES__INDEX_SELECTION_HPP
#define UTILITIES__INDEX_SELECTION_HPP

#include <cstdint>
#include <mstd/enum.hpp>
#include <optional>
#include <string>
#include <vector>

#define SELECTION_ERROR_LIST(X) \
    X(None)                     \
    X(Unknown)                  \
    X(NeedsPython)              \
    X(InvalidStartIndex)        \
    X(OutOfRangeStartIndex)     \
    X(InvalidEndIndex)          \
    X(OutOfRangeEndIndex)       \
    X(InvalidAtomIndex)         \
    X(OutOfRangeAtomIndex)      \
    X(EmptySelection)           \
    X(EndIndexBeforeStartIndex)

MSTD_ENUM(SelectionError, std::uint8_t, SELECTION_ERROR_LIST);

#undef SELECTION_ERROR_LIST

/**
 * @brief Tag type for selections
 *
 */
struct SelectionTag
{
    std::vector<int> indices;

    SelectionError error = SelectionError::None;

    /// set if the selection grammar is used: the expression can only be
    /// resolved once the start/moldescriptor files are known (finalize)
    std::optional<std::string> expression = std::nullopt;
};

namespace utilities
{
    [[nodiscard]]
    std::string describeSelectionError(
        SelectionError     error,
        const std::string &rawExpression
    );

    [[nodiscard]]
    SelectionTag parseIndexList(const std::string &expression);

    [[nodiscard]]
    SelectionTag parseIndexListNoPython(const std::string &expression);

}   // namespace utilities

#endif   // UTILITIES__INDEX_SELECTION_HPP
