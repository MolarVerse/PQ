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

#include "cvs/cvInfo/cvSpecManager.hpp"

#include <algorithm>
#include <utility>

#include "cvs/cvInfo/cvSpec.hpp"

namespace cv
{
    /**
     * @brief Adds a new collective variable specification to the manager
     *
     * @details a specification with the same label is replaced and keeps its
     * place in the order
     *
     * @param spec The collective variable specification to add
     */
    void CVSpecManager::addCVSpec(const CVSpec &spec)
    {
        const auto existing =
            std::ranges::find(_specs, spec.label, &CVSpec::label);

        if (existing != _specs.end())
        {
            *existing = spec;
        }
        else
        {
            _specs.push_back(spec);
        }
    }

    /**
     * @brief Appends a specification whose label is not in the manager yet
     *
     * @details Unlike addCVSpec this does not search the label, so the caller
     * has to make sure that the label is new. It saves a linear search per
     * specification when many specifications are added.
     *
     * @param spec The collective variable specification to append
     */
    void CVSpecManager::appendCVSpec(CVSpec spec)
    {
        _specs.push_back(std::move(spec));
    }

    /**
     * @brief Checks if a specification with the given label exists
     *
     * @param label The label of the collective variable specification
     * @return true if the manager holds a specification with this label
     */
    bool CVSpecManager::contains(const CVLabel &label) const
    {
        return std::ranges::contains(_specs, label, &CVSpec::label);
    }

    /**
     * @brief Retrieves a collective variable specification by its label
     *
     * @param label The label of the collective variable specification to
     * retrieve
     * @return An optional containing the CVSpec if found, or std::nullopt if
     * not found
     */
    std::optional<CVSpec> CVSpecManager::getCVSpec(const CVLabel &label) const
    {
        const auto existing = std::ranges::find(_specs, label, &CVSpec::label);

        if (existing == _specs.end())
        {
            return std::nullopt;
        }

        return *existing;
    }
}   // namespace cv
