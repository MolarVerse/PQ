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

#include <utility>

#include "exceptions.hpp"

namespace cv
{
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
                    .nAtoms                 = 4,
                    .duplicatedAtomsAllowed = true,
                    .prohibitedAtomPairs =
                        std::vector<CVAtomsRestrictions::ProhibitedAtomPair>{
                            CVAtomsRestrictions::ProhibitedAtomPair{0, 1},
                            CVAtomsRestrictions::ProhibitedAtomPair{2, 3}
                        }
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
