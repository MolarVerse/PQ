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

#include "bondType.hpp"
#include "units/units.hpp"

/**
 * @brief tests operator== for BondType
 *
 */
TEST(TestBondType, operatorEqual)
{
    ff::BondType bondType1(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    ff::BondType bondType2(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    ff::BondType bondType3(
        BondId{1},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    ff::BondType bondType4(
        BondId{0},
        BondParams{
            .equilibrium   = 2.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    ff::BondType bondType5(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 3.0 * kcal_per_mol / angstrom / angstrom
        }
    );

    EXPECT_TRUE(bondType1 == bondType2);
    EXPECT_FALSE(bondType1 == bondType3);
    EXPECT_FALSE(bondType1 == bondType4);
    EXPECT_FALSE(bondType1 == bondType5);
}
