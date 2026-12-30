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

#include "cvs/cvInfo/cvValueInfo.hpp"

namespace cv
{
    /**
     * @brief Creates a CVValueInfo object for the given CVType
     *
     * @param type The type of the CV
     * @return An optional containing the CVValueInfo if the type is recognized,
     * std::nullopt otherwise
     */
    std::optional<CVValueInfo> CVValueInfo::create(CVType type)
    {
        switch (type)
        {
            case CVType::Distance:
            case CVType::GyrationRadius:
                return CVValueInfo{
                    .valueType  = CVValueType::Distance,
                    .isPeriodic = false,
                    .isSigned   = false
                };
            case CVType::VectorAngle:
            case CVType::PlaneAngle:
            case CVType::Angle:
                return CVValueInfo{
                    .valueType  = CVValueType::Angle,
                    .isPeriodic = false,
                    .isSigned   = false
                };
            case CVType::Dihedral:
                return CVValueInfo{
                    .valueType  = CVValueType::Angle,
                    .isPeriodic = true,
                    .isSigned   = true
                };
            case CVType::DifferenceCV: return std::nullopt;
        }
        std::unreachable();
    }
}   // namespace cv
