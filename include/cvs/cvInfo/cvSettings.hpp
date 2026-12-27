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

#ifndef CVS__CV_INFO__CV_SETTINGS_HPP
#define CVS__CV_INFO__CV_SETTINGS_HPP

#include <variant>
#include <vector>

#include "strongTypes.hpp"

namespace cv
{
    struct CVSpec;

    /**
     * @brief Settings for mass-weighted CVs
     *
     * @details Specifies whether the CV should be mass-weighted, meaning that
     * the contribution of each atom to the CV is scaled by its mass.
     */
    struct MassWeightedSettings
    {
        bool massWeighted;

        explicit MassWeightedSettings(bool massWeighted);
    };

    /**
     * @brief Settings for a CV that is composed of other CVs
     *
     * @details Specifies the list of CVs that make up this CV.
     */
    struct CVofCVSettings
    {
        std::vector<CVLabel> cvs;

        explicit CVofCVSettings(const std::vector<CVLabel> &cvs);
    };

    /**
     * @brief Settings for an atomic CV
     *
     * @details Specifies the list of atom indices that define this CV.
     */
    struct AtomicCVSettings
    {
        std::vector<GlobalAtomIndex> atomIndices;

        explicit AtomicCVSettings(
            const std::vector<GlobalAtomIndex> &atomIndices
        );
    };

    /**
     * @brief Settings for the gyration radius CV
     *
     * @details Inherits mass-weighted and atomic CV settings, as the gyration
     * radius CV can be mass-weighted and is defined by a set of atoms.
     */
    struct GyrationRadiusSettings : public MassWeightedSettings,
                                    public AtomicCVSettings
    {
        static constexpr bool defaultMassWeighted = false;

        explicit GyrationRadiusSettings(
            bool                                massWeighted,
            const std::vector<GlobalAtomIndex> &atomIndices
        );
    };

    using CVSettings = std::variant<
        std::monostate,
        AtomicCVSettings,
        GyrationRadiusSettings,
        CVofCVSettings>;

    [[nodiscard]]
    const std::vector<GlobalAtomIndex> &getAtomIndices(const CVSpec &spec);

}   // namespace cv

#endif   // CVS__CV_INFO__CV_SETTINGS_HPP
