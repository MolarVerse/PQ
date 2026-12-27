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

#include "cvs/cvInfo/cvSettings.hpp"

#include "cvs/cvInfo/cvSpec.hpp"

namespace cv
{
    /**
     * @brief Constructs an AtomicCVSettings object with the given atom indices.
     *
     * @param atomIndices_ The indices of the atoms involved in the CV.
     */
    AtomicCVSettings::AtomicCVSettings(
        const std::vector<GlobalAtomIndex> &atomIndices_
    )
        : atomIndices(atomIndices_)
    {
    }

    /**
     * @brief Constructs a MassWeightedSettings object with the given mass
     * weighting flag.
     *
     * @param massWeighted_ Indicates whether the CV should be mass-weighted.
     */
    MassWeightedSettings::MassWeightedSettings(bool massWeighted_)
        : massWeighted(massWeighted_)
    {
    }

    /**
     * @brief Constructs a CVofCVSettings object with the given CV labels.
     *
     * @param cvs_ The labels of the CVs involved in the CV of CV.
     */
    CVofCVSettings::CVofCVSettings(const std::vector<CVLabel> &cvs_) : cvs(cvs_)
    {
    }

    /**
     * @brief Constructs a GyrationRadiusSettings object with the given atom
     * indices.
     *
     * @param atomIndices_ The indices of the atoms involved in the gyration
     * radius calculation.
     */
    GyrationRadiusSettings::GyrationRadiusSettings(
        bool                                massWeighted_,
        const std::vector<GlobalAtomIndex> &atomIndices_
    )
        : MassWeightedSettings(massWeighted_), AtomicCVSettings(atomIndices_)
    {
    }

    /**
     * @brief get the atom indices of a spec of an atomic CV
     *
     * @details This function retrieves the atom indices from the CV settings of
     * the given specification. It works for any CV settings that contain atom
     * indices, such as AtomicCVSettings and GyrationRadiusSettings. If the
     * settings do not contain atom indices, an exception is thrown.
     */
    const std::vector<GlobalAtomIndex> &getAtomIndices(const CVSpec &spec)
    {
        return std::visit(
            [&spec](const auto &settings)
                -> const std::vector<GlobalAtomIndex> &
            {
                if constexpr (requires { settings.atomIndices; })
                {
                    return settings.atomIndices;
                }
                else
                {
                    throw exc::InternalException(
                        std::format(
                            "CV '{}': the settings do not hold atom indices",
                            spec.label.get()
                        )
                    );
                }
            },
            spec.settings
        );
    }
}   // namespace cv
