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

#include "cvs/cv/cvUtils.hpp"

#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"

namespace cv
{
    /**
     * @brief Get the number of atoms associated with a given collective
     * variable type.
     *
     * @param type The type of collective variable.
     * @return size_t The number of atoms involved in the collective variable.
     */
    [[nodiscard]]
    size_t getNumberOfAtoms(CVType type)
    {
        switch (type)
        {
            case CVType::Distance: return DistanceCV::nAtoms;
            case CVType::Angle: return AngleCV::nAtoms;
            case CVType::Dihedral: return DihedralCV::nAtoms;
        }

        std::unreachable();
    }
}   // namespace cv
