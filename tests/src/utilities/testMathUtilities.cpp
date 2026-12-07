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
#include <limits>

#include "mathUtilities.hpp"
#include "units/temperature.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

/**
 * @brief tests utilities::compare function for double type
 *
 */
TEST(TestMathUtilities, compare)
{
    const double value1 = 1.0;
    EXPECT_TRUE(utilities::compare(value1, value1));
    EXPECT_FALSE(
        utilities::compare(
            value1,
            value1 + std::numeric_limits<double>::epsilon()
        )
    );

    const auto &value2 = linalg::Vec3D(1.0, 2.0, 3.0);
    EXPECT_TRUE(utilities::compare(value2, value2));
    EXPECT_FALSE(
        utilities::compare(
            value2,
            value2 + linalg::Vec3D(
                         value2[0],
                         value2[1],
                         std::numeric_limits<double>::epsilon()
                     )
        )
    );
}

/**
 * @brief tests sign template function (here tests only for double data type)
 *
 */
TEST(TestMathUtilities, sign)
{
    EXPECT_EQ(utilities::sign(2.0), 1);
    EXPECT_EQ(utilities::sign(-2.0), -1);
    EXPECT_EQ(utilities::sign(0.0), 0);
}

/**
 * @brief tests compare and sign for dimensionful quantities
 */
TEST(TestMathUtilities, quantities)
{
    const auto valueA = 2.0 * angstrom;
    const auto valueB = -2.0 * angstrom;

    EXPECT_EQ(utilities::sign(valueA), 1);
    EXPECT_EQ(utilities::sign(valueB), -1);
    EXPECT_EQ(utilities::sign(0.0 * angstrom), 0);

    EXPECT_TRUE(utilities::compare(valueA, valueA));
    EXPECT_FALSE(utilities::compare(valueA, valueB));
    EXPECT_TRUE(
        utilities::compare(valueA, valueA + 1e-9 * angstrom, 1e-8 * angstrom)
    );
    EXPECT_FALSE(
        utilities::compare(valueA, valueA + 1e-7 * angstrom, 1e-8 * angstrom)
    );

    // different unit types, plain-number tolerance in the unit of rhs
    const auto lhs =
        (1.0 * elementary_charge * elementary_charge) * coulomb_prefactor;
    const auto rhs = 332.063714 * kcal_per_mol * angstrom;
    EXPECT_TRUE(utilities::compare(lhs, rhs, 1.0e-3));
    EXPECT_FALSE(utilities::compare(lhs, rhs, 1.0e-9));
    EXPECT_TRUE(utilities::compare(lhs, rhs, 1.0e-3 * kcal_per_mol * angstrom));
    EXPECT_TRUE(
        utilities::compare(1.0 * mstd::units::nm, 10.0 * angstrom, 1e-9)
    );
}

/**
 * @brief tests utilities::compare<T>(a, b, tolerance) — 3-arg overload with a
 * user-supplied tolerance.
 */
TEST(TestMathUtilities, compareWithTolerance)
{
    // utilities::compare uses strict `<`, so a == b only compares equal when
    // the tolerance is strictly positive.
    EXPECT_TRUE(utilities::compare(1.0, 1.0 + 1e-9, 1e-8));
    EXPECT_FALSE(utilities::compare(1.0, 1.0 + 1e-7, 1e-8));
    EXPECT_FALSE(utilities::compare(0.0, 0.0, 0.0));
    EXPECT_TRUE(utilities::compare(0.0, 0.0, 1e-12));
    EXPECT_FALSE(utilities::compare(1.0, 2.0, 0.5));
}

/**
 * @brief tests utilities::compare(Vec3D, Vec3D, tolerance) — Vec3D
 * utilities::compare with a user-supplied tolerance.
 */
TEST(TestMathUtilities, compareVec3DWithTolerance)
{
    const auto vec1 = linalg::Vec3D(1.0, 2.0, 3.0);
    const auto vec2 = linalg::Vec3D(1.0 + 1e-9, 2.0, 3.0 - 1e-9);
    EXPECT_TRUE(utilities::compare(vec1, vec2, 1e-8));
    EXPECT_FALSE(utilities::compare(vec1, vec2, 1e-10));
}

/**
 * @brief tests kroneckerDelta(i, j): 1 when i == j, 0 otherwise.
 */
TEST(TestMathUtilities, kroneckerDelta)
{
    EXPECT_EQ(utilities::kroneckerDelta(0U, 0U), 1U);
    EXPECT_EQ(utilities::kroneckerDelta(1U, 1U), 1U);
    EXPECT_EQ(utilities::kroneckerDelta(0U, 1U), 0U);
    EXPECT_EQ(utilities::kroneckerDelta(5U, 7U), 0U);
}

/**
 * @brief tests isZero template function for the double data type. Uses
 * exact equality, so subnormal but non-zero values are not "zero".
 */
TEST(TestMathUtilities, isZero)
{
    EXPECT_TRUE(utilities::isZero(0.0));
    EXPECT_TRUE(utilities::isZero(-0.0));
    EXPECT_FALSE(utilities::isZero(1.0));
    EXPECT_FALSE(utilities::isZero(std::numeric_limits<double>::epsilon()));
    EXPECT_FALSE(utilities::isZero(std::numeric_limits<double>::min()));
}

/**
 * @brief tests isZero for unit-carrying quantities, which use the
 * quantity's own zero() instead of T(0)
 */
TEST(TestMathUtilities, isZeroQuantity)
{
    EXPECT_TRUE(utilities::isZero(mstd::units::delta<K>(0.0)));
    EXPECT_TRUE(utilities::isZero(mstd::units::delta<K>(-0.0)));
    EXPECT_FALSE(utilities::isZero(mstd::units::delta<K>(1.0)));
    EXPECT_FALSE(utilities::isZero(mstd::units::delta<K>(-1e-300)));

    const Temperature absolute = mstd::units::point<K>(0.0);
    EXPECT_TRUE(utilities::isZero(absolute.quantity_from_zero()));
    EXPECT_FALSE(
        utilities::isZero(mstd::units::point<K>(300.0).quantity_from_zero())
    );
}

/**
 * @brief angleDifference(A, B) is B - A: the angle that has to be added to A
 * to get B
 */
TEST(TestMathUtilities, angleDifference)
{
    const auto difference = [](double angleA, double angleB, bool wrap)
    {
        return utilities::angleDifference(angleA * rad, angleB * rad, wrap)
            .numerical_value_in(rad);
    };

    EXPECT_DOUBLE_EQ(difference(0.25, 1.0, true), 0.75);
    EXPECT_DOUBLE_EQ(difference(1.0, 0.25, true), -0.75);
    EXPECT_DOUBLE_EQ(difference(2.0, 2.0, true), 0.0);
    EXPECT_DOUBLE_EQ(difference(-1.0, 1.0, true), 2.0);
}

/**
 * @brief with wrapping the difference is mapped to [-pi, pi], without it is
 * the plain difference
 */
TEST(TestMathUtilities, angleDifferenceWrap)
{
    const auto difference = [](double angleA, double angleB, bool wrap)
    {
        return utilities::angleDifference(angleA * rad, angleB * rad, wrap)
            .numerical_value_in(rad);
    };

    // from 170 degrees to -170 degrees is 20 degrees forward
    const auto tenDegrees = 10.0 * M_PI / 180.0;
    EXPECT_NEAR(
        difference(M_PI - tenDegrees, -M_PI + tenDegrees, true),
        2.0 * tenDegrees,
        1e-12
    );
    EXPECT_NEAR(
        difference(-M_PI + tenDegrees, M_PI - tenDegrees, true),
        -2.0 * tenDegrees,
        1e-12
    );
    EXPECT_NEAR(
        difference(M_PI - tenDegrees, -M_PI + tenDegrees, false),
        (-2.0 * M_PI) + (2.0 * tenDegrees),
        1e-12
    );

    // several turns are removed
    EXPECT_NEAR(difference(0.0, 7.0 * M_PI / 2.0, true), -M_PI / 2.0, 1e-12);
    EXPECT_NEAR(difference(0.0, -7.0 * M_PI / 2.0, true), M_PI / 2.0, 1e-12);
    EXPECT_NEAR(
        difference(0.0, 7.0 * M_PI / 2.0, false),
        7.0 * M_PI / 2.0,
        1e-12
    );

    // the result stays inside the interval
    for (int step = 0; step <= 54; ++step)
    {
        const auto angleB  = -10.0 + (0.37 * step);
        const auto wrapped = difference(0.3, angleB, true);

        EXPECT_LE(wrapped, M_PI + 1e-12);
        EXPECT_GE(wrapped, -M_PI - 1e-12);
    }
}
