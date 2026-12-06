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

#include "hybridSettings.hpp"

#include <algorithm>
#include <format>
#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"

#ifdef PYTHON_ENABLED
#include "selection.hpp"
#endif

/**
 * @brief resolve the pending innerRegionCenter selection expression and
 * bring all user given index lists into canonical form (sorted, unique)
 *
 * @details the lists are stored in the order the user gave them. Duplicates
 * would count an atom twice in the center of mass, so they are removed here,
 * independent of how the lists were specified (indices or selection grammar).
 *
 * @param fileSettings
 * @param jobType
 *
 * @throw exc::InputFileException if the selection is invalid or empty
 */
void HybridSettings::finalize(const FileSettings &fileSettings, JobType jobType)
{
    _isActive = isHybridJobtype(jobType);

    if (_innerRegionCenterExpression.has_value())
    {
        const auto expression = *_innerRegionCenterExpression;
        _innerRegionCenterExpression.reset();

#ifdef PYTHON_ENABLED
        const auto selection = pq_python::select(
            expression,
            fileSettings.get_startFile(),
            fileSettings.get_molDescriptorFile()
        );

        if (selection.empty() ||
            std::ranges::any_of(selection, [](int index) { return index < 0; }))
        {
            throw exc::InputFileException(
                std::format(
                    "Invalid selection \"{}\" for \"inner_region_center\": "
                    "the selection is empty or contains negative atom indices",
                    expression
                )
            );
        }

        _innerRegionCenter.setByUser(
            std::vector<size_t>(selection.begin(), selection.end())
        );
#else
        static_cast<void>(fileSettings);
        throw exc::InputFileException(
            std::format(
                "Selection \"{}\" for \"inner_region_center\" requires "
                "PQ to be built with Python bindings",
                expression
            )
        );
#endif
    }

    const auto normalize = [](auto &setting)
    {
        if (!setting.isSetByUser())
            return;

        auto indices = setting.get();
        std::ranges::sort(indices);
        const auto [first, last] = std::ranges::unique(indices);
        indices.erase(first, last);
        setting.setByUser(indices);
    };

    normalize(_innerRegionCenter);
    normalize(_forcedCoreList);
    normalize(_forcedLayerList);
    normalize(_forcedOuterList);
}

/**
 * @brief check if the hybrid settings are active based on the job type
 *
 * @return bool
 */
bool HybridSettings::isActive() const { return _isActive; }
