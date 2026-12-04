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

#ifndef UNITS__TEMPERATURE_HPP
#define UNITS__TEMPERATURE_HPP

#include "quantity.hpp"

/// absolute temperature (point on the Kelvin scale)
using Temperature =
    mstd::units::quantity_point<mstd::units::temperature[mstd::units::K]>;
/// temperature difference (interval on the Kelvin scale)
using TemperatureDiff =
    mstd::quantity<mstd::units::temperature[mstd::units::K]>;

/**
 * @brief absolute temperature from a plain number in Kelvin
 */
[[nodiscard]]
Temperature toTemperature(double temperature);

/**
 * @brief absolute temperature multiplied by a dimensionless factor
 */
[[nodiscard]]
Temperature scaleAbsTemp(Temperature absTemp, double scalar);

/**
 * @brief dimensionless ratio of two absolute temperatures
 */
[[nodiscard]]
Quantity tempRatio(Temperature absTemp, Temperature refTemp);

#endif   // UNITS__TEMPERATURE_HPP
