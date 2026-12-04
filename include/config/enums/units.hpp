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

#ifndef CONFIG__ENUMS__UNITS_HPP
#define CONFIG__ENUMS__UNITS_HPP

#include <cstdint>
#include <mstd/enum/enum.hpp>

#define UNIT_LABEL_STYLE_LIST(X) X(H5MD) X(Input) X(Symbol)

/**
 * @brief Selects which text a unit is rendered as
 *
 * - H5MD:   label written to the unit attribute of H5MD files
 * - Input:  spelling accepted in the input file
 * - Symbol: mp-units symbol of the unit (e.g. "Å")
 */
MSTD_ENUM(UnitLabelStyle, std::uint8_t, UNIT_LABEL_STYLE_LIST)

#undef UNIT_LABEL_STYLE_LIST

#endif   // CONFIG__ENUMS__UNITS_HPP
