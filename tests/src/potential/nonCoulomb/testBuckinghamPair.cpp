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

#include <cmath>
#include <vector>

#include "buckinghamPair.hpp"
#include "units/units.hpp"

/**
 * @brief tests the equals operator of BuckinghamPair
 *
 */
TEST(TestBuckinghamPair, equalsOperator)
{
    const ExtVdwType vdwType1{0};
    const ExtVdwType vdwType2{1};
    const ExtVdwType vdwType3{2};

    const auto nonCoulombPair1 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );

    const auto nonCoulombPair2 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_TRUE(nonCoulombPair1 == nonCoulombPair2);

    const auto nonCoulombPair3 = pot::BuckinghamPair(
        vdwType2,
        vdwType1,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_TRUE(nonCoulombPair1 == nonCoulombPair3);

    const auto nonCoulombPair4 = pot::BuckinghamPair(
        vdwType1,
        vdwType3,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_FALSE(nonCoulombPair1 == nonCoulombPair4);

    const auto nonCoulombPair5 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        2.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_FALSE(nonCoulombPair1 == nonCoulombPair5);

    const auto nonCoulombPair6 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 3.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_FALSE(nonCoulombPair1 == nonCoulombPair6);

    const auto nonCoulombPair7 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 4.0 / angstrom,
            .c6      = 4.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_FALSE(nonCoulombPair1 == nonCoulombPair7);

    const auto nonCoulombPair8 = pot::BuckinghamPair(
        vdwType1,
        vdwType2,
        1.0 * angstrom,
        BuckinghamParams{
            .scaling = 2.0 * kcal_per_mol,
            .dRho    = 3.0 / angstrom,
            .c6      = 5.0 * kcal_per_mol * angstrom6
        }
    );
    EXPECT_FALSE(nonCoulombPair1 == nonCoulombPair8);
}

/**
 * @brief tests the calculation of the energy and force of a BuckinghamPair
 *
 */
TEST(TestBuckinghamPair, calculateEnergyAndForces)
{
    const auto   coefficients = std::vector<double>{2.0, 4.0, 3.0};
    const auto   rncCutoff    = 3.0;
    const double energyCutoff = 1.0;
    const double forceCutoff  = 2.0;

    const auto potential = pot::BuckinghamPair(
        rncCutoff * angstrom,
        energyCutoff * kcal_per_mol,
        forceCutoff * kcal_per_mol / angstrom,
        BuckinghamParams{
            .scaling = coefficients[0] * kcal_per_mol,
            .dRho    = coefficients[1] / angstrom,
            .c6      = coefficients[2] * kcal_per_mol * angstrom6
        }
    );

    auto distance        = 2.0;
    auto [energy, force] = potential.calculate(distance * angstrom);

    auto helper = coefficients[0] * ::exp(coefficients[1] * distance);

    EXPECT_DOUBLE_EQ(
        energy.numerical_value_in(kcal_per_mol),
        helper + (coefficients[2] / ::pow(distance, 6)) - energyCutoff -
            (forceCutoff * (rncCutoff - distance))
    );
    EXPECT_DOUBLE_EQ(
        force.numerical_value_in(kcal_per_mol / angstrom),
        (-helper * coefficients[1]) +
            (6.0 * coefficients[2] / ::pow(distance, 7)) - forceCutoff
    );
}
