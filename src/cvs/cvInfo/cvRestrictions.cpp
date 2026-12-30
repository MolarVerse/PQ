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

#include "cvs/cvInfo/cvRestrictions.hpp"

#include <numeric>
#include <utility>
#include <vector>

#include "exceptions.hpp"

namespace cv
{

    namespace
    {
        constexpr size_t atomsPerVector = 2;
        constexpr size_t atomsPerPlane  = 3;

        /// consecutive positions in blocks: (3, 2) gives {{0, 1, 2}, {3, 4, 5}}
        std::vector<CVAtomsRestrictions::DistinctGroup> consecutiveBlocks(
            size_t blockSize,
            size_t blockCount
        )
        {
            std::vector<CVAtomsRestrictions::DistinctGroup> groups(
                blockCount,
                CVAtomsRestrictions::DistinctGroup(blockSize)
            );

            size_t first = 0;
            for (auto &group : groups)
            {
                // NOTE: std::ranges::iota not available in gcc-14
                // NOLINTNEXTLINE(modernize-use-ranges)
                std::iota(group.begin(), group.end(), first);
                first += blockSize;
            }

            return groups;
        }
    }   // namespace

    /**
     * @brief Returns the CVAtomsRestrictions structure specifying the allowed
     * number of atoms and related constraints for a given CV type.
     *
     * @param type The CV type for which the atom restrictions are requested.
     *
     * @return CVAtomsRestrictions The structure containing the number of atoms
     * and the equality condition.
     */
    CVAtomsRestrictions getCVAtomsRestrictions(CVType type)
    {
        switch (type)
        {
            case CVType::Distance:
                return {
                    .nAtoms = 2,
                };
            case CVType::Angle:
                return {
                    .nAtoms = 3,
                };
            case CVType::VectorAngle:
                return {
                    .nAtoms                 = 2 * atomsPerVector,
                    .duplicatedAtomsAllowed = true,
                    .distinctGroups = consecutiveBlocks(atomsPerVector, 2)
                };
            case CVType::PlaneAngle:
                return {
                    .nAtoms                 = 2 * atomsPerPlane,
                    .duplicatedAtomsAllowed = true,
                    .distinctGroups = consecutiveBlocks(atomsPerPlane, 2)
                };
            case CVType::Dihedral:
                return {
                    .nAtoms = 4,
                };
            case CVType::GyrationRadius:
                return {.nAtoms = 2, .nAtomsCondition = Equality::MIN};
            case CVType::DifferenceCV:
                throw exc::InternalException{
                    "CVAtomsRestrictions not defined for DifferenceCV type"
                };
        }

        std::unreachable();
    }

}   // namespace cv
