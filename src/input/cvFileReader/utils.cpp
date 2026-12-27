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

#include <unordered_set>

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

    /**
     * @brief Finds a raw CV specification by its label.
     *
     * @param label The label of the CV to find.
     * @return A pointer to the raw CV specification if found, nullptr
     * otherwise.
     */
    const RawCVSpec *RawCVSpecManager::_find(const CVLabel &label) const
    {
        const auto iter = std::ranges::find(_cvs, label, &RawCVSpec::label);
        return iter == _cvs.end() ? nullptr : &*iter;
    }

    /**
     * @brief Formats a cycle of CV dependencies for error reporting.
     *
     * @param path The current path of CV labels being traversed.
     * @param label The CV label where the cycle was detected.
     * @return A string representation of the cycle.
     */
    std::string RawCVSpecManager::_formatCycle(
        const std::vector<CVLabel> &path,
        const CVLabel              &label
    )
    {
        std::string cycle;
        bool        found = false;
        for (const auto &subPath : path)
        {
            if (subPath == label)
                found = true;
            if (found)
            {
                if (!cycle.empty())
                    cycle += " -> ";
                cycle += subPath.get();
            }
        }
        if (!cycle.empty())
            cycle += " -> " + label.get();

        return cycle;
    }

    /**
     * @brief Checks for cyclic dependencies in the raw CV specifications.
     *
     * This function is called recursively to traverse the dependency graph
     * of CVs and detect cycles.
     *
     * @param rawCV The current raw CV specification being checked.
     * @param done A set of CV labels that have already been processed.
     * @param path The current path of CV labels being traversed.
     * @throws std::runtime_error if a cyclic dependency is detected.
     */
    // NOLINTBEGIN(misc-no-recursion)
    void RawCVSpecManager::checkCyclicDependencies(
        const RawCVSpec             &rawCV,
        std::unordered_set<CVLabel> &done,
        std::vector<CVLabel>        &path
    ) const
    {
        if (done.contains(rawCV.label))
            return;

        // check if reached again while in progress
        if (std::ranges::contains(path, rawCV.label))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: the CV '{}' depends on itself: {}",
                    rawCV.lineNumber,
                    rawCV.label.get(),
                    _formatCycle(path, rawCV.label)
                )
            );
        }

        path.push_back(rawCV.label);

        const auto inputs = rawCV.dependentCVs.isSetBySomeone()
                                ? rawCV.dependentCVs.get()
                                : std::vector<CVLabel>{};

        for (const auto &input : inputs)
        {
            const auto *inputSpec = _find(input);
            if (inputSpec == nullptr)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: the CV '{}' uses '{}', which is not defined "
                        "in the section CVS",
                        rawCV.lineNumber,
                        rawCV.label.get(),
                        input.get()
                    )
                );
            }
            _checkCyclicDependencies(*inputSpec, done, path);
        }

        path.pop_back();
        done.insert(rawCV.label);
    }
    // NOLINTEND(misc-no-recursion)

}   // namespace input::cv
