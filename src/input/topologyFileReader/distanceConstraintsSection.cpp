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

#include "distanceConstraintsSection.hpp"

#include <format>

#include "constraints.hpp"
#include "distanceConstraint.hpp"
#include "exceptions.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace input::topology
{

    /**
     * @brief processes the distance constraints section of the topology file
     *
     * @details one line of the distance constraints section contains 4
     * elements:
     * 1. atom index 1
     * 2. atom index 2
     * 3. lower distance
     * 4. upper distance
     * 5. spring constant
     * 6. dk/dt
     *
     * @param lineElements
     * @param lineNumber the line number in the topology file being processed
     * @param data Reference to the TopologyProcessData object that holds the
     * simulation box, constraints, and force field information.
     *
     * @throws exc::TopologyException if number of elements in line is
     * not 4
     * @throws exc::TopologyException if atom indices are the same
     * (=same atoms)
     * @throws exc::TopologyException if lower distance is greater than
     * upper distance
     */
    void DistanceConstraintsSection::processSection(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        TopologyProcessData      &data
    )
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 6)
        {
            throw exc::TopologyException(
                std::format(
                    "Wrong number of arguments in topology file \"Distance "
                    "Constraints\" section at line {} - number of elements has "
                    "to be 6!",
                    lineNumber
                )
            );
        }

        const auto atom1         = stoul(lineElements[0]);
        const auto atom2         = stoul(lineElements[1]);
        const auto lowerDistance = stod(lineElements[2]) * angstrom;
        const auto upperDistance = stod(lineElements[3]) * angstrom;
        const auto springConstant =
            stod(lineElements[4]) * kcal_per_mol / (angstrom * angstrom);
        const auto dSpringConstantDt =
            stod(lineElements[5]) * kcal_per_mol / (angstrom * angstrom * fs);
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        if (atom1 == atom2)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file \"Distance "
                    "Constraints\" at line {} - atoms cannot be the same!",
                    lineNumber
                )
            );
        }

        if (lowerDistance > upperDistance)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file \"Distance "
                    "Constraints\" at line {} - lower distance cannot be "
                    "greater "
                    "than upper distance!",
                    lineNumber
                )
            );
        }

        auto &simBox = data.simulationBox;

        const auto [molecule1, atomIndex1] =
            simBox->findMoleculeByGlobalAtomIndex(atom1);
        const auto [molecule2, atomIndex2] =
            simBox->findMoleculeByGlobalAtomIndex(atom2);

        auto distanceConstraint = constraints::DistanceConstraint(
            molecule1,
            molecule2,
            atomIndex1,
            atomIndex2,
            lowerDistance,
            upperDistance,
            springConstant,
            dSpringConstantDt
        );

        data.constraints->addDistanceConstraint(distanceConstraint);
    }

    /**
     * @brief returns the keyword of the distance constraints section
     *
     * @return "dist_constraints"
     */
    std::string DistanceConstraintsSection::keyword()
    {
        return "dist_constraints";
    }

    /**
     * @brief checks if distance constraints sections ends normally
     *
     * @param endedNormal
     * @param lineNumber the line number in the topology file being processed
     *
     * @throws exc::TopologyException if endedNormal is false
     */
    void DistanceConstraintsSection::endedNormally(
        bool   endedNormal,
        size_t lineNumber
    ) const
    {
        if (!endedNormal)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file error in \"Distance Constraints\" section "
                    "at "
                    "line "
                    "{} - no end of section found!",
                    lineNumber
                )
            );
        }
    }

}   // namespace input::topology
