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

#include "input/cvFileReader/utils.hpp"

#include "exceptions.hpp"
#include "stringUtilities.hpp"

namespace input::cv
{

    /**
     * @brief Adds a raw bias specification to the manager.
     *
     * @param spec The raw bias specification to add.
     */
    void RawBiasSpecManager::add(const RawBiasSpec &spec)
    {
        _specs.emplace_back(spec);
    }

    /**
     * @brief Retrieves all raw bias specifications stored in the manager.
     *
     * @return A constant reference to the vector of raw bias specifications.
     */
    const std::vector<RawBiasSpec> &RawBiasSpecManager::getSpecs() const
    {
        return _specs;
    }

    /**
     * Parses a line of key-value pairs separated by '='.
     *
     * @param lineElements The elements of the line to parse.
     * @param lineNumber The line number for error reporting.
     * @return A map of key-value pairs.
     * @throws std::runtime_error if any element does not contain '='.
     */
    std::unordered_map<std::string, std::string> parseKeyValueLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        std::unordered_map<std::string, std::string> result;
        for (const auto &element : lineElements)
        {
            const auto pos = element.find('=');
            if (pos == std::string::npos)
            {
                throw exc::CVFileException(
                    std::format(
                        "Invalid key-value pair '{}' at line {}",
                        element,
                        lineNumber
                    )
                );
            }
            const auto key =
                utilities::toLowerAndReplaceDashesCopy(element.substr(0, pos));
            const auto value = element.substr(pos + 1);

            if (key.empty())
            {
                throw exc::CVFileException(
                    std::format(
                        "Empty key in key-value pair '{}' at line {}",
                        element,
                        lineNumber
                    )
                );
            }

            if (result.contains(key))
            {
                throw exc::CVFileException(
                    std::format(
                        "Duplicate key '{}' in key-value pair '{}' at line {}",
                        key,
                        element,
                        lineNumber
                    )
                );
            }

            result[key] = value;
        }
        return result;
    }

}   // namespace input::cv
