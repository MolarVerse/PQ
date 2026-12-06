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
#include <numbers>

#include "units/unitVariants.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

namespace
{
    constexpr double TOLERANCE = 1e-9;

    // 1 kcal/mol in eV (ase.units, CODATA 2014)
    constexpr double KCAL_PER_MOL_IN_EV = 0.04336410390059322;

    // 1 Angstrom/fs in sqrt(eV/amu)
    constexpr double ANGSTROM_PER_FS_IN_SQRT_EV_PER_AMU = 10.1805057;
}   // namespace

/**
 * @brief the label of a unit depends on the requested style
 */
TEST(TestUnitVariants, unitLabelStyles)
{
    // own variant, because the selectable units use the input spelling
    const UnitVariant<UnitChoice<"nm", mstd::units::nm, "nanometre">>
        nanometre{};

    EXPECT_EQ(unitLabel(nanometre, UnitLabelStyle::Input), "nm");
    EXPECT_EQ(unitLabel(nanometre, UnitLabelStyle::H5MD), "nanometre");
    EXPECT_EQ(unitLabel(nanometre, UnitLabelStyle::Symbol), "nm");
}

/**
 * @brief the H5MD label falls back to the input spelling
 */
TEST(TestUnitVariants, h5mdLabelDefaultsToName)
{
    const LengthUnit angstromUnit =
        UnitChoice<"Angstrom", mstd::units::angstrom>{};
    const ForceUnit forceUnit = UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>{};

    EXPECT_EQ(unitLabel(angstromUnit, UnitLabelStyle::H5MD), "Angstrom");
    EXPECT_EQ(unitLabel(forceUnit, UnitLabelStyle::H5MD), "eV Angstrom-1");
    EXPECT_EQ(unitLabel(forceUnit, UnitLabelStyle::Input), "eV Angstrom-1");
}

/**
 * @brief the symbol of angle units
 */
TEST(TestUnitVariants, unitLabelSymbol)
{
    const AngleUnit radian = UnitChoice<"rad", mstd::units::rad>{};

    EXPECT_EQ(unitLabel(radian, UnitLabelStyle::Symbol), "rad");
}

/**
 * @brief length conversion for every selectable length unit
 */
TEST(TestUnitVariants, toUnitLength)
{
    const auto length = 2.0 * angstrom;

    const LengthUnit angstromUnit =
        UnitChoice<"Angstrom", mstd::units::angstrom>{};
    const LengthUnit nanometre = UnitChoice<"nm", mstd::units::nm>{};
    const LengthUnit picometre = UnitChoice<"pm", mstd::units::pm>{};
    const LengthUnit metre     = UnitChoice<"m", mstd::units::metre>{};
    const LengthUnit bohrUnit  = UnitChoice<"Bohr", mstd::units::bohr>{};

    EXPECT_NEAR(toUnit(length, angstromUnit), 2.0, TOLERANCE);
    EXPECT_NEAR(toUnit(length, nanometre), 0.2, TOLERANCE);
    EXPECT_NEAR(toUnit(length, picometre), 200.0, TOLERANCE);
    EXPECT_NEAR(toUnit(length, metre), 2.0e-10, 1e-18);
    EXPECT_NEAR(toUnit(length, bohrUnit), 3.7794522492, 1e-6);
}

/**
 * @brief a vector of lengths is converted component-wise
 */
TEST(TestUnitVariants, toUnitLengthVector)
{
    const Pos3D      position  = linalg::Vec3D{1.0, 2.0, 3.0} * angstrom;
    const LengthUnit nanometre = UnitChoice<"nm", mstd::units::nm>{};

    const auto converted = toUnit(position, nanometre);

    EXPECT_NEAR(converted[0], 0.1, TOLERANCE);
    EXPECT_NEAR(converted[1], 0.2, TOLERANCE);
    EXPECT_NEAR(converted[2], 0.3, TOLERANCE);
}

/**
 * @brief angle conversion between degree and radian
 */
TEST(TestUnitVariants, toUnitAngle)
{
    const Angle     angle  = 180.0 * deg;
    const AngleUnit degree = UnitChoice<"deg", mstd::units::deg>{};
    const AngleUnit radian = UnitChoice<"rad", mstd::units::rad>{};

    EXPECT_NEAR(toUnit(angle, degree), 180.0, 1e-9);
    EXPECT_NEAR(toUnit(angle, radian), std::numbers::pi, 1e-9);
}

/**
 * @brief velocity conversion between Angstrom/s and Angstrom/fs
 */
TEST(TestUnitVariants, toUnitVelocity)
{
    const Vel3D velocity = linalg::Vec3D{1.0e15, 0.0, -2.0e15} * angstrom / s;

    const VelocityUnit perSecond =
        UnitChoice<"Angstrom s-1", mstd::units::angstrom / mstd::units::s>{};
    const VelocityUnit perFemtosecond =
        UnitChoice<"Angstrom fs-1", mstd::units::angstrom / mstd::units::fs>{};

    const auto inSeconds = toUnit(velocity, perSecond);
    EXPECT_NEAR(inSeconds[0], 1.0e15, 1.0);
    EXPECT_NEAR(inSeconds[2], -2.0e15, 1.0);

    const auto inFemtoseconds = toUnit(velocity, perFemtosecond);
    EXPECT_NEAR(inFemtoseconds[0], 1.0, TOLERANCE);
    EXPECT_NEAR(inFemtoseconds[1], 0.0, TOLERANCE);
    EXPECT_NEAR(inFemtoseconds[2], -2.0, TOLERANCE);
}

/**
 * @brief the internal force unit is already per mol
 */
TEST(TestUnitVariants, toUnitForceKcalPerMol)
{
    const Force3D force =
        linalg::Vec3D{1.0, -2.0, 3.0} * kcal_per_mol / angstrom;
    const ForceUnit unit = UnitChoice<
        "kcal mol-1 Angstrom-1",
        mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>{};

    const auto converted = toUnit(force, unit);

    EXPECT_NEAR(converted[0], 1.0, TOLERANCE);
    EXPECT_NEAR(converted[1], -2.0, TOLERANCE);
    EXPECT_NEAR(converted[2], 3.0, TOLERANCE);
}

/**
 * @brief eV is per particle, so the force is divided by Avogadro's constant
 */
TEST(TestUnitVariants, toUnitForceElectronvolt)
{
    const Force3D force =
        linalg::Vec3D{1.0, -2.0, 3.0} * kcal_per_mol / angstrom;
    const ForceUnit unit = UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>{};

    const auto converted = toUnit(force, unit);

    EXPECT_NEAR(converted[0], KCAL_PER_MOL_IN_EV, 1e-8);
    EXPECT_NEAR(converted[1], -2.0 * KCAL_PER_MOL_IN_EV, 1e-8);
    EXPECT_NEAR(converted[2], 3.0 * KCAL_PER_MOL_IN_EV, 1e-8);
}

/**
 * @brief momentum is mass times velocity in the selected unit
 */
TEST(TestUnitVariants, toUnitMomentum)
{
    const Mass  mass     = 2.0 * g_per_mol;
    const Vel3D velocity = linalg::Vec3D{1.0e15, 0.0, 0.0} * angstrom / s;

    const MomentumUnit pqUnit = UnitChoice<
        "g mol-1 Angstrom fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom /
            mstd::units::fs>{};
    const MomentumUnit ase = UnitChoice<
        "sqrt(eV/amu) g mol-1",
        sqrt(mstd::units::electronvolt / mstd::units::amu) * mstd::units::g /
            mstd::units::mol>{};

    const auto inPq = toUnit(mass * velocity, pqUnit);
    EXPECT_NEAR(inPq[0], 2.0, TOLERANCE);
    EXPECT_NEAR(inPq[1], 0.0, TOLERANCE);

    const auto inAse = toUnit(mass * velocity, ase);
    EXPECT_NEAR(inAse[0], 2.0 * ANGSTROM_PER_FS_IN_SQRT_EV_PER_AMU, 1e-5);
}
