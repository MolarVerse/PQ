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

#include "angleType.hpp"
#include "units/units.hpp"

/**
 * @brief tests operator== for AngleType
 *
 */
TEST(TestAngleType, operatorEqual)
{
    ff::AngleType angleType1(
        AngleId{0},
        AngleParams{
            .equilibrium   = 1.0 * rad,
            .forceConstant = 2.0 * kcal_per_mol / rad / rad
        }
    );
    ff::AngleType angleType2(
        AngleId{0},
        AngleParams{
            .equilibrium   = 1.0 * rad,
            .forceConstant = 2.0 * kcal_per_mol / rad / rad
        }
    );
    ff::AngleType angleType3(
        AngleId{1},
        AngleParams{
            .equilibrium   = 1.0 * rad,
            .forceConstant = 2.0 * kcal_per_mol / rad / rad
        }
    );
    ff::AngleType angleType4(
        AngleId{0},
        AngleParams{
            .equilibrium   = 2.0 * rad,
            .forceConstant = 2.0 * kcal_per_mol / rad / rad
        }
    );
    ff::AngleType angleType5(
        AngleId{0},
        AngleParams{
            .equilibrium   = 1.0 * rad,
            .forceConstant = 3.0 * kcal_per_mol / rad / rad
        }
    );

    EXPECT_TRUE(angleType1 == angleType2);
    EXPECT_FALSE(angleType1 == angleType3);
    EXPECT_FALSE(angleType1 == angleType4);
    EXPECT_FALSE(angleType1 == angleType5);
}
