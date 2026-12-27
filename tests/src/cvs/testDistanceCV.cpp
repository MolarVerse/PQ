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
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include "atom.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

class TestDistanceCV : public TestCV
{
   protected:
    static double _value(
        cv::DistanceCV              &distanceCV,
        const molsys::SimulationBox &simulationBox
    );
};

double TestDistanceCV::_value(
    cv::DistanceCV              &distanceCV,
    const molsys::SimulationBox &simulationBox
)
{
    // the positions may have changed since the last evaluation
    distanceCV.clearCache();

    return distanceCV.calculate(simulationBox).numerical_value_in(angstrom);
}

/**
 * @brief the value of the CV is the distance of the two atoms
 */
TEST_F(TestDistanceCV, calculate)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({3.0, 4.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    EXPECT_DOUBLE_EQ(_value(distanceCV, _simulationBox), 5.0);

    _setPosition(atom2, {1.0, 2.0, 2.0});
    EXPECT_DOUBLE_EQ(_value(distanceCV, _simulationBox), 3.0);

    _setPosition(atom2, {0.0, 0.0, 0.0});
    EXPECT_DOUBLE_EQ(_value(distanceCV, _simulationBox), 0.0);
}

/**
 * @brief the distance does not depend on the order of the atoms
 */
TEST_F(TestDistanceCV, calculateIsSymmetric)
{
    auto *atom1 = _addAtom({0.3, 1.2, -0.7});
    auto *atom2 = _addAtom({2.9, -0.4, 1.9});

    cv::DistanceCV forward(
        CVLabel("forward"),
        std::monostate{},
        {atom1, atom2}
    );
    cv::DistanceCV backward(
        CVLabel("backward"),
        std::monostate{},
        {atom2, atom1}
    );

    EXPECT_DOUBLE_EQ(
        _value(forward, _simulationBox),
        _value(backward, _simulationBox)
    );
}

/**
 * @brief the minimum image is used in every direction
 */
TEST_F(TestDistanceCV, calculateUsesTheMinimumImage)
{
    auto *atom1 = _addAtom({0.5, 0.5, 0.5});
    auto *atom2 = _addAtom({9.5, 0.5, 0.5});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    EXPECT_NEAR(_value(distanceCV, _simulationBox), 1.0, 1e-12);

    _setPosition(atom2, {9.5, 9.5, 0.5});
    EXPECT_NEAR(_value(distanceCV, _simulationBox), std::numbers::sqrt2, 1e-12);

    _setPosition(atom2, {9.5, 9.5, 9.5});
    EXPECT_NEAR(_value(distanceCV, _simulationBox), std::numbers::sqrt3, 1e-12);

    _setPosition(atom2, {5.5, 0.5, 0.5});
    EXPECT_NEAR(_value(distanceCV, _simulationBox), 5.0, 1e-12);

    _setPosition(atom2, {-3.5, 0.5, 0.5});
    EXPECT_NEAR(_value(distanceCV, _simulationBox), 4.0, 1e-12);
}

/**
 * @brief the difference is the plain difference of two distances
 */
TEST_F(TestDistanceCV, difference)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({1.0, 0.0, 0.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    EXPECT_DOUBLE_EQ(
        distanceCV.difference(5.0 * angstrom, 3.0 * angstrom)
            .numerical_value_in(angstrom),
        2.0
    );
    EXPECT_DOUBLE_EQ(
        distanceCV.difference(3.0 * angstrom, 5.0 * angstrom)
            .numerical_value_in(angstrom),
        -2.0
    );
    EXPECT_DOUBLE_EQ(
        distanceCV.difference(4.0 * angstrom, 4.0 * angstrom)
            .numerical_value_in(angstrom),
        0.0
    );
}

/**
 * @brief the atoms are kept in the order of the constructor
 */
TEST_F(TestDistanceCV, atoms)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({1.0, 0.0, 0.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    ASSERT_EQ(distanceCV.get_atoms().size(), cv::DistanceCV::nAtoms);
    EXPECT_EQ(cv::DistanceCV::nAtoms, 2);
    EXPECT_EQ(distanceCV.get_atoms()[0], atom1);
    EXPECT_EQ(distanceCV.get_atoms()[1], atom2);
}

/**
 * @brief the description names both atoms
 */
TEST_F(TestDistanceCV, describe)
{
    auto *atom1 = _addAtom("OW", {0.0, 0.0, 0.0});
    auto *atom2 = _addAtom("HW", {1.0, 0.0, 0.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    EXPECT_EQ(
        distanceCV.describe(),
        R"(distanceCV, distance CV between atom "OW" and atom "HW")"
    );
}

/**
 * @brief the force is along the bond: the first atom gets -dE/dCV times the
 * unit vector from the second to the first atom, the second atom the opposite
 */
TEST_F(TestDistanceCV, applyBiasForceAlongTheBond)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({3.0, 4.0, 0.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    static_cast<void>(distanceCV.applyBiasForce(
        _simulationBox,
        10.0 * kcal_per_mol / angstrom
    ));

    // d = r1 - r2 = (-3, -4, 0), |d| = 5, F1 = -10 * d / 5
    EXPECT_NEAR(_force(atom1, 0), 6.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 1), 8.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 2), 0.0, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), -6.0, 1e-12);
    EXPECT_NEAR(_force(atom2, 1), -8.0, 1e-12);
    EXPECT_NEAR(_force(atom2, 2), 0.0, 1e-12);
}

/**
 * @brief a positive slope of the energy pulls the atoms together, a negative
 * one pushes them apart, and no slope gives no force
 */
TEST_F(TestDistanceCV, applyBiasForceDirection)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    static_cast<void>(
        distanceCV.applyBiasForce(_simulationBox, 1.5 * kcal_per_mol / angstrom)
    );
    EXPECT_NEAR(_force(atom1, 0), 1.5, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), -1.5, 1e-12);

    _resetForces({atom1, atom2});
    static_cast<void>(distanceCV.applyBiasForce(
        _simulationBox,
        -1.5 * kcal_per_mol / angstrom
    ));
    EXPECT_NEAR(_force(atom1, 0), -1.5, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), 1.5, 1e-12);

    _resetForces({atom1, atom2});
    static_cast<void>(
        distanceCV.applyBiasForce(_simulationBox, 0.0 * kcal_per_mol / angstrom)
    );
    for (const auto *atom : {atom1, atom2})
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_DOUBLE_EQ(_force(atom, axis), 0.0);
        }
    }
}

/**
 * @brief the bias force is added to the force that is already on the atoms
 */
TEST_F(TestDistanceCV, applyBiasForceAccumulates)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});

    atom1->set_force(linalg::Vec3D{1.0, 2.0, 3.0} * kcal_per_mol / angstrom);

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    static_cast<void>(
        distanceCV.applyBiasForce(_simulationBox, 1.0 * kcal_per_mol / angstrom)
    );
    static_cast<void>(
        distanceCV.applyBiasForce(_simulationBox, 1.0 * kcal_per_mol / angstrom)
    );

    EXPECT_NEAR(_force(atom1, 0), 3.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 1), 2.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 2), 3.0, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), -2.0, 1e-12);
}

/**
 * @brief the bias force follows the minimum image across the boundary
 */
TEST_F(TestDistanceCV, applyBiasForceUsesTheMinimumImage)
{
    auto *atom1 = _addAtom({0.5, 5.0, 5.0});
    auto *atom2 = _addAtom({9.5, 5.0, 5.0});

    const cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    // the image of the second atom is at -0.5: atom 1 is at +1 from it
    static_cast<void>(
        distanceCV.applyBiasForce(_simulationBox, 2.0 * kcal_per_mol / angstrom)
    );

    EXPECT_NEAR(_force(atom1, 0), -2.0, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), 2.0, 1e-12);
}

/**
 * @brief the forces are minus the derivative of the energy with respect to
 * the positions: F = -dE/dCV * dCV/dx, for several geometries including
 * pairs that are connected through the boundary
 */
TEST_F(TestDistanceCV, applyBiasForceEqualsTheNumericalGradient)
{
    const std::vector<std::array<std::array<double, 3>, 2>> geometries{
        {{{0.0, 0.0, 0.0}, {1.2, -0.7, 2.3}}},
        {{{4.1, 5.2, 6.3}, {2.9, 1.1, 8.4}}},
        {{{0.4, 5.0, 5.0}, {9.7, 4.0, 6.1}}},
        {{{9.9, 9.8, 0.1}, {0.2, 0.3, 9.6}}},
        {{{3.0, 3.0, 3.0}, {3.0, 3.0, 4.5}}},
    };
    const auto slope = 3.7;

    for (const auto &geometry : geometries)
    {
        _simulationBox.get_atoms().clear();
        auto *atom1 = _addAtom(geometry[0]);
        auto *atom2 = _addAtom(geometry[1]);

        cv::DistanceCV distanceCV(
            CVLabel("distanceCV"),
            std::monostate{},
            {atom1, atom2}
        );

        static_cast<void>(distanceCV.applyBiasForce(
            _simulationBox,
            slope * kcal_per_mol / angstrom
        ));

        for (auto *atom : {atom1, atom2})
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto gradient = _derivative(
                    atom,
                    axis,
                    [&]() { return _value(distanceCV, _simulationBox); }
                );

                EXPECT_NEAR(_force(atom, axis), -slope * gradient, 1e-7)
                    << atom->get_name() << " axis " << axis;
            }
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(_force(atom1, axis) + _force(atom2, axis), 0.0, 1e-12);
        }
    }
}
