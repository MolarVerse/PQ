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

#ifndef CVS__CV__CV_RESTRICTIONS_HPP
#define CVS__CV__CV_RESTRICTIONS_HPP

#include "enums/cv.hpp"
#include "exceptionTypes.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /**
     * @brief Structure representing the allowed number of atoms for a given CV
     * type
     */
    struct CVRestrictions
    {
        size_t   nAtoms;
        Equality nAtomsCondition;
        bool     duplicatedAtomsAllowed = false;
        bool     massWeightedAllowed    = false;
    };

    [[nodiscard]]
    CVRestrictions getCVRestrictions(CVType type);

    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions&      restrictions,
        size_t                     nAtoms,
        const CVLabel&             label,
        std::optional<std::string> message
    );
    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions& restrictions,
        size_t                nAtoms,
        const CVLabel&        label
    );
    template <ExceptionType Exc>
    void checkDuplicatedAtoms(
        const std::vector<GlobalAtomIndex>& atomIndices,
        const CVRestrictions&               restrictions,
        const CVLabel&                      label,
        std::optional<std::string>          message
    );

}   // namespace cv

#endif   // CVS__CV__CV_RESTRICTIONS_HPP
