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

#include <array>
#include <memory>
#include <numbers>

#include "box.hpp"
#include "defaults.hpp"
#include "orthorhombicBox.hpp"
#include "triclinicBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d/vector3dClass.hpp"
#include "vectorNear.hpp"

TEST(TestOrthoRhombicBox, setBoxDimensions)
{
    const Pos3D boxDimensions = linalg::Vec3D{1.0, 2.0, 3.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);
    EXPECT_EQ(box.get_boxDimensions(), boxDimensions);
}

TEST(TestBox, clonedGeometryIsIndependent)
{
    const Pos3D boxDimensions = linalg::Vec3D{1.0, 2.0, 3.0} * angstrom;
    std::array<std::unique_ptr<molsys::Box>, 2> boxes{
        std::make_unique<molsys::OrthorhombicBox>(boxDimensions),
        std::make_unique<molsys::TriclinicBox>(
            boxDimensions,
            linalg::Vec3D{90.0, 90.0, 60.0} * deg,
            false
        )
    };
    const std::array expectedVolumes{6.0, 3.0 * std::numbers::sqrt3};
    constexpr double tolerance = 1e-12;

    for (size_t i = 0; i < boxes.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto      &box            = *boxes.at(i);
        const auto expectedVolume = expectedVolumes.at(i);
        EXPECT_NEAR(
            box.getVolume().numerical_value_in(angstrom * angstrom * angstrom),
            expectedVolume,
            tolerance
        );

        auto candidate = box.clone();
        candidate->scaleBox(linalg::diagonalMatrix(2.0));

        EXPECT_VECTOR_NEAR(
            candidate->get_boxDimensions().numerical_value_in(angstrom),
            linalg::Vec3D(2.0, 4.0, 6.0),
            tolerance
        );
        EXPECT_NEAR(
            candidate->getVolume().numerical_value_in(
                angstrom * angstrom * angstrom
            ),
            8.0 * expectedVolume,
            tolerance
        );
        EXPECT_EQ(box.get_boxDimensions(), boxDimensions);
        EXPECT_NEAR(
            box.getVolume().numerical_value_in(angstrom * angstrom * angstrom),
            expectedVolume,
            tolerance
        );

        box.scaleBox(linalg::diagonalMatrix(3.0));
        EXPECT_NEAR(
            box.getVolume().numerical_value_in(angstrom * angstrom * angstrom),
            27.0 * expectedVolume,
            tolerance
        );
        EXPECT_NEAR(
            candidate->getVolume().numerical_value_in(
                angstrom * angstrom * angstrom
            ),
            8.0 * expectedVolume,
            tolerance
        );
    }
}

TEST(TestOrthoRhombicBox, calcBoxDimFromDensity)
{
    const Pos3D boxDimensions = {
        1.0 * angstrom,
        1.0 * angstrom,
        1.0 * angstrom
    };
    const Density density   = 1.0 * g_per_mol / angstrom3 / avogadro_constant;
    const auto    totalMass = 1.0 * g_per_mol;
    EXPECT_VECTOR_NEAR(
        molsys::OrthorhombicBox::calcBoxDimFromDensity(totalMass, density)
            .numerical_value_in(angstrom),
        boxDimensions.numerical_value_in(angstrom),
        1e-12
    );
}

TEST(TestOrthoRhombicBox, calculateVolume)
{
    const Pos3D boxDimensions = linalg::Vector3D{1.0, 2.0, 3.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);
    EXPECT_EQ(
        box.getVolume().numerical_value_in(angstrom * angstrom * angstrom),
        6.0
    );
}

TEST(TestOrthoRhombicBox, applyPeriodicBoundaryConditions)
{
    const Pos3D boxDimensions = linalg::Vector3D{1.0, 2.0, 3.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);

    Pos3D position = linalg::Vector3D{0.5, 1.5, 2.5} * angstrom;
    box.applyPBC(position);

    const Pos3D expectedPosition = linalg::Vector3D{0.5, -0.5, -0.5} * angstrom;
    EXPECT_EQ(position, expectedPosition);
}

TEST(TestOrthoRhombicBox, scaleBox)
{
    const Pos3D boxDimensions = linalg::Vector3D{1.0, 2.0, 3.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);

    const linalg::tensor3D scaleFactors =
        diagonalMatrix(linalg::Vec3D{2.0, 2.0, 2.0});
    box.scaleBox(scaleFactors);

    const Pos3D expectedBoxDimensions =
        linalg::Vector3D{2.0, 4.0, 6.0} * angstrom;
    EXPECT_EQ(box.get_boxDimensions(), expectedBoxDimensions);
}

TEST(TestOrthoRhombicBox, getMinimalBoxDimension)
{
    const Pos3D boxDimensions = linalg::Vector3D{2.0, 1.0, 3.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);

    EXPECT_EQ(box.getMinimalBoxDimension(), 1.0 * angstrom);
}

TEST(TestOrthoRhombicBox, calculateShiftVector)
{
    const Pos3D boxDimensions = linalg::Vector3D{1.0, 1.0, 1.0} * angstrom;
    auto        box           = molsys::OrthorhombicBox(boxDimensions);
    const Pos3D vector        = linalg::Vector3D{0.2, 1.2, -0.8} * angstrom;

    EXPECT_EQ(box.calcShiftVector(vector)[0], 0.0 * angstrom);
    EXPECT_EQ(box.calcShiftVector(vector)[1], 1.0 * angstrom);
    EXPECT_EQ(box.calcShiftVector(vector)[2], -1.0 * angstrom);
}

TEST(TestOrthoRhombicBox, wrapPositionIntoBox)
{
    const Pos3D      boxDimensions = linalg::Vector3D{1.0, 1.0, 1.0} * angstrom;
    auto             box           = molsys::OrthorhombicBox(boxDimensions);
    constexpr double tolerance     = 1e-10;
    const Pos3D      vector = linalg::Vector3D{1.2, 1.7, -0.6} * angstrom;

    EXPECT_VECTOR_NEAR(
        box.wrapPositionIntoBox(vector).numerical_value_in(angstrom),
        linalg::Vec3D(0.2, -0.3, 0.4),
        tolerance
    );
}

TEST(TestOrthoRhombicBox, periodicityMasksBoxDimensions)
{
    const Pos3D boxDimensions = linalg::Vector3D{1.0, 2.0, 3.0} * angstrom;
    molsys::OrthorhombicBox box(boxDimensions);

    using enum molsys::Periodicity;
    constexpr std::array periodicities{NON_PERIODIC, X, Y, Z, XY, XZ, YZ, XYZ};
    constexpr std::array expectedPeriodicAxes{
        std::array{false, false, false},
        std::array{true, false, false},
        std::array{false, true, false},
        std::array{false, false, true},
        std::array{true, true, false},
        std::array{true, false, true},
        std::array{false, true, true},
        std::array{true, true, true},
    };

    for (size_t i = 0; i < periodicities.size(); ++i)
    {
        const auto matrix = box.getBoxMatrix(periodicities.at(i));
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const auto expected = expectedPeriodicAxes.at(i).at(axis)
                                      ? box.get_boxDimensions()[axis]
                                      : defaults::VACUUM_BOX_DIMENSION;
            EXPECT_DOUBLE_EQ(
                matrix[axis][axis].numerical_value_in(angstrom),
                expected.numerical_value_in(angstrom)
            );
        }
    }
}

TEST(TestPeriodicity, periodicAxes)
{
    using enum molsys::Periodicity;

    EXPECT_EQ(
        molsys::periodicAxes(NON_PERIODIC),
        (std::array{false, false, false})
    );
    EXPECT_EQ(molsys::periodicAxes(XZ), (std::array{true, false, true}));
    EXPECT_EQ(molsys::periodicAxes(XYZ), (std::array{true, true, true}));
}
