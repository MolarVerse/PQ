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

#include "cvs/cv/cvSpec.hpp"

namespace cv
{
    /**
     * @brief Adds a new collective variable specification to the manager
     *
     * @param spec The collective variable specification to add
     */
    void CVSpecManager::addCVSpec(const CVSpec &spec)
    {
        _specs.insert_or_assign(spec.label, spec);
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
        if (_specs.contains(label))
            return _specs.at(label);

        return std::nullopt;
    }

    /**
     * @brief Retrieves all collective variable specifications managed by this
     * manager
     *
     * @return A vector containing all CVSpec instances
     */
    std::vector<CVSpec> CVSpecManager::getAllCVSpecs() const
    {
        std::vector<CVSpec> specs;
        specs.reserve(_specs.size());
        for (const auto &pair : _specs) specs.push_back(pair.second);
        return specs;
    }
}   // namespace cv
