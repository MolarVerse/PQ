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

#ifndef CONFIG__ENUMS__FILE_HPP
#define CONFIG__ENUMS__FILE_HPP

#include <cstdint>
#include <mstd/enum.hpp>

/**
 * @brief file format of the MD trajectory (positions, velocities, forces and
 * charges)
 */
enum class TrajectoryFormat : std::uint8_t;

#define TRAJECTORY_FORMAT_LIST(X) \
    X(XYZ)                        \
    X(EXTXYZ)                     \
    X(H5MD)                       \
    X(ASE)                        \
    X(ZARR)

MSTD_ENUM(TrajectoryFormat, std::uint8_t, TRAJECTORY_FORMAT_LIST)

#undef TRAJECTORY_FORMAT_LIST

#define CONTENT_LIST(X)     \
    X(POSITIONS, 1U << 0U)  \
    X(VELOCITIES, 1U << 1U) \
    X(FORCES, 1U << 2U)     \
    X(CHARGES, 1U << 3U)

MSTD_ENUM_BITFLAG(Content, std::uint8_t, CONTENT_LIST)

#undef CONTENT_LIST

#define ENERGY_LIKE_FILE_LIST(X) \
    X(ENERGY)                    \
    X(INSTANTANEOUS_ENERGY)      \
    X(INFO)

MSTD_ENUM(EnergyLikeFile, std::uint8_t, ENERGY_LIKE_FILE_LIST)

#undef ENERGY_LIKE_FILE_LIST

#endif   // CONFIG__ENUMS__FILE_HPP
