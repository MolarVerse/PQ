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

#ifndef UTILITIES__STRING_UTILITIES_HPP
#define UTILITIES__STRING_UTILITIES_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/**
 * @brief utilities is a namespace for all utility functions
 */
namespace utilities
{
    [[nodiscard]]
    std::string removeComments(std::string &, const std::string_view &);

    [[nodiscard]]
    std::vector<std::string> getLineCommands(const std::string &, size_t);

    [[nodiscard]]
    std::vector<std::string> splitString(const std::string &);

    [[nodiscard]]
    std::string toLowerCopy(std::string);
    [[nodiscard]]
    std::string toLowerCopy(std::string_view);
    [[nodiscard]]
    std::string toLowerAndReplaceDashesCopy(std::string);
    [[nodiscard]]
    std::string toLowerAndReplaceDashesCopy(std::string_view);
    [[nodiscard]]
    std::string firstLetterToUpperCaseCopy(std::string);
    [[nodiscard]]
    std::string shellQuote(std::string_view);

    void addSpaces(std::string &, const std::string &, size_t);

    [[nodiscard]]
    size_t stringToFiniteSizeT(const std::string &);
    [[nodiscard]]
    std::uint_fast32_t stringToUintFast32t(const std::string &);
    [[nodiscard]]
    std::uint64_t stringToULL(const std::string &str);
    [[nodiscard]]
    int stringToInt(const std::string &);
    [[nodiscard]]
    double stringToFiniteDouble(const std::string &);

    [[nodiscard]]
    bool keywordToBool(const std::vector<std::string> &);

    template <typename K, typename V>
    [[nodiscard]]
    std::string toString(const std::unordered_map<K, V> &unordered_map);

}   // namespace utilities

#endif   // UTILITIES__STRING_UTILITIES_HPP
