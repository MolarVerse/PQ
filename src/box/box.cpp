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

#include "box.hpp"

#include "units/unit_types.hpp"

namespace molsys
{
    /**
     * @brief which of the x, y and z directions are periodic
     *
     * @param per the periodicity of the box
     * @return std::array<bool, 3>
     */
    std::array<bool, 3> periodicAxes(Periodicity per)
    {
        using enum Periodicity;

        return {
            per == X || per == XY || per == XZ || per == XYZ,
            per == Y || per == XY || per == YZ || per == XYZ,
            per == Z || per == XZ || per == YZ || per == XYZ
        };
    }

    /**
     * @brief Construct a new Box object
     *
     * @param boxDimensions
     * @param angles
     */
    Box::Box(const Pos3D &boxDimensions, const Angle3D &angles)
        : _boxDimensions(boxDimensions), _angles(angles)
    {
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get the box angles
     *
     * @return const Angle3D&
     */
    const Angle3D &Box::getBoxAngles() const { return _angles.get(); }

}   // namespace molsys
