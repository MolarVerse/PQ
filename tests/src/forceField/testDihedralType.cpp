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

#include "dihedralType.hpp"
#include "units/units.hpp"

/**
 * @brief tests operator== for DihedralType
 *
 */
TEST(TestDihedralType, operatorEqual)
{
    ff::DihedralType dihedralType1(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 3.0 * rad
        }
    );
    ff::DihedralType dihedralType2(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 3.0 * rad
        }
    );
    ff::DihedralType dihedralType3(
        DihedralId{1},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 3.0 * rad
        }
    );
    ff::DihedralType dihedralType4(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 2.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 3.0 * rad
        }
    );
    ff::DihedralType dihedralType5(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 3.0,
            .phaseShift    = 3.0 * rad
        }
    );
    ff::DihedralType dihedralType6(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 4.0 * rad
        }
    );

    EXPECT_TRUE(dihedralType1 == dihedralType2);
    EXPECT_FALSE(dihedralType1 == dihedralType3);
    EXPECT_FALSE(dihedralType1 == dihedralType4);
    EXPECT_FALSE(dihedralType1 == dihedralType5);
    EXPECT_FALSE(dihedralType1 == dihedralType6);
}
