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

#ifndef CONFIG__RIGID_WATER_GEOMETRY_HPP
#define CONFIG__RIGID_WATER_GEOMETRY_HPP

#include "units/unit_types.hpp"

static constexpr Distance SPC_OH_DIST = 1.0 * mstd::units::angstrom;
static constexpr Distance SPC_HH_DIST = 1.632993162 * mstd::units::angstrom;

static constexpr Distance SPC_E_OH_DIST = SPC_OH_DIST;
static constexpr Distance SPC_E_HH_DIST = SPC_HH_DIST;

static constexpr Distance SPC_DC_OH_DIST = SPC_OH_DIST;
static constexpr Distance SPC_DC_HH_DIST = SPC_HH_DIST;

static constexpr Distance H2O_DC_OH_DIST = 0.958 * mstd::units::angstrom;
static constexpr Distance H2O_DC_HH_DIST = 1.56441 * mstd::units::angstrom;

static constexpr Distance TIP3P_OH_DIST = 0.9572 * mstd::units::angstrom;
static constexpr Distance TIP3P_HH_DIST = 1.5139 * mstd::units::angstrom;

static constexpr Distance OPC3_OH_DIST = 0.97888 * mstd::units::angstrom;
static constexpr Distance OPC3_HH_DIST = 1.598492306 * mstd::units::angstrom;

#endif   // CONFIG__RIGID_WATER_GEOMETRY_HPP
