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

#include <gtest/gtest.h>

#include "units/temperature.hpp"

namespace
{
    constexpr double TOLERANCE = 1e-12;
}   // anonymous namespace

/**
 * @brief a number in Kelvin becomes an absolute temperature
 */
TEST(TestTemperature, toTemperature)
{
    const auto temperature = toTemperature(300.0);

    EXPECT_NEAR(
        temperature.quantity_from_zero().numerical_value_in(mstd::units::K),
        300.0,
        TOLERANCE
    );
}

/**
 * @brief scaling multiplies the absolute temperature
 */
TEST(TestTemperature, scaleAbsTemp)
{
    const auto scaled = scaleAbsTemp(toTemperature(300.0), 0.5);

    EXPECT_NEAR(
        scaled.quantity_from_zero().numerical_value_in(mstd::units::K),
        150.0,
        TOLERANCE
    );
}

/**
 * @brief scaling by one and by zero
 */
TEST(TestTemperature, scaleAbsTempIdentityAndZero)
{
    const auto temperature = toTemperature(273.15);

    EXPECT_NEAR(
        scaleAbsTemp(temperature, 1.0)
            .quantity_from_zero()
            .numerical_value_in(mstd::units::K),
        273.15,
        TOLERANCE
    );
    EXPECT_NEAR(
        scaleAbsTemp(temperature, 0.0)
            .quantity_from_zero()
            .numerical_value_in(mstd::units::K),
        0.0,
        TOLERANCE
    );
}

/**
 * @brief the ratio of two absolute temperatures is dimensionless
 */
TEST(TestTemperature, tempRatio)
{
    const auto ratio = tempRatio(toTemperature(300.0), toTemperature(150.0));

    EXPECT_NEAR(ratio.numerical_value_in(mstd::units::one), 2.0, TOLERANCE);
}
