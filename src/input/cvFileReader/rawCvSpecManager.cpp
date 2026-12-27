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

#include "input/cvFileReader/rawCvSpecManager.hpp"

#include "input/cvFileReader/utils.hpp"

namespace input::cv
{

    /**
     * @brief Adds a raw CV specification to the manager.
     *
     * @param cv The raw CV specification to add.
     */
    void RawCVSpecManager::add(const RawCVSpec &cv) { _cvs.emplace_back(cv); }

    /**
     * @brief Retrieves all raw CV specifications stored in the manager.
     *
     * @return A constant reference to the vector of raw CV specifications.
     */
    const std::vector<RawCVSpec> &RawCVSpecManager::getCVs() const
    {
        return _cvs;
    }

    /**
     * @brief Checks if a raw CV specification with the given label exists in
     * the manager.
     *
     * @param label The label of the CV to check.
     * @return True if a CV with the given label exists, false otherwise.
     */
    bool RawCVSpecManager::contains(const CVLabel &label) const
    {
        return std::ranges::any_of(
            _cvs,
            [&](const RawCVSpec &cv) { return cv.label == label; }
        );
    }

    /**
     * @brief Finds a raw CV specification by its label.
     *
     * @param label The label of the CV to find.
     * @return A pointer to the raw CV specification if found, nullptr
     * otherwise.
     */
    const RawCVSpec *RawCVSpecManager::find(const CVLabel &label) const
    {
        const auto iter = std::ranges::find(_cvs, label, &RawCVSpec::label);
        return iter == _cvs.end() ? nullptr : &*iter;
    }

}   // namespace input::cv
