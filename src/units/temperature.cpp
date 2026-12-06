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

#include "units/temperature.hpp"

/**
 * @brief Converts a double representing a temperature in Kelvin to a
 * Temperature object.
 *
 * @param temperature
 * @return Temperature
 */
Temperature toTemperature(double temperature)
{
    return mstd::units::point<mstd::units::K>(temperature);
}

/**
 * @brief Scales an absolute temperature by a given scalar.
 *
 * @param absTemp The absolute temperature to scale.
 * @param scalar The scalar value to multiply the absolute temperature by.
 * @return Temperature The scaled absolute temperature.
 */
Temperature scaleAbsTemp(Temperature absTemp, double scalar)
{
    return Temperature{absTemp.quantity_from_zero() * scalar};
}

/**
 * @brief Computes the ratio of two absolute temperatures.
 *
 * @param absTemp The absolute temperature.
 * @param refTemp The reference absolute temperature.
 * @return Quantity The ratio of the absolute temperature to the reference
 * temperature.
 */
Quantity tempRatio(Temperature absTemp, Temperature refTemp)
{
    return absTemp.quantity_from_zero() / refTemp.quantity_from_zero();
}
