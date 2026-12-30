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

#ifndef CONFIG__ENUMS__CV_HPP
#define CONFIG__ENUMS__CV_HPP

#include <cstdint>
#include <mstd/enum.hpp>

#define BIAS_TYPE_LIST(X) X(Harmonic)

MSTD_ENUM(BiasType, std::uint8_t, BIAS_TYPE_LIST)

#undef BIAS_TYPE_LIST

// the enumerators are the names of the CV types in the CV file; Distance and
// Angle are also the names of the quantities of unit_types.hpp
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"

#define CV_TYPE_LIST(X) \
    X(Distance)         \
    X(Angle)            \
    X(Dihedral)         \
    X(GyrationRadius)   \
    X(DifferenceCV)     \
    X(VectorAngle)      \
    X(PlaneAngle)

MSTD_ENUM(CVType, std::uint8_t, CV_TYPE_LIST)

#undef CV_TYPE_LIST

#define EQUALITY_LIST(X) X(EQ) X(MIN)

MSTD_ENUM(Equality, std::uint8_t, EQUALITY_LIST);

#undef EQUALITY_LIST

#define CV_VALUE_TYPE_LIST(X) X(Distance) X(Angle)

MSTD_ENUM(CVValueType, std::uint8_t, CV_VALUE_TYPE_LIST)

#undef CV_VALUE_TYPE_LIST

#pragma GCC diagnostic pop

#endif   // CONFIG__ENUMS__CV_HPP
