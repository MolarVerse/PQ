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
#include "cvs/cv/angleCV.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

using Geometry = std::array<std::array<double, 3>, 3>;

class TestAngleCV : public TestCV
{
   protected:
    static double _value(
        cv::AngleCV                 &angleCV,
        const molsys::SimulationBox &simulationBox
    );

    static double _differenceInRad(
        const cv::AngleCV &angleCV,
        double             valueA,
        double             valueB
    );
};

double TestAngleCV::_value(
    cv::AngleCV                 &angleCV,
    const molsys::SimulationBox &simulationBox
)
{
    // the positions may have changed since the last evaluation
    angleCV.clearCache();

    return angleCV.calculate(simulationBox).numerical_value_in(rad);
}

double TestAngleCV::_differenceInRad(
    const cv::AngleCV &angleCV,
    double             valueA,
    double             valueB
)
{
    return angleCV.difference(valueA * rad, valueB * rad)
        .numerical_value_in(rad);
}

/**
 * @brief the value is the angle at the first atom (the vertex) between the
 * directions to the other two atoms
 */
TEST_F(TestAngleCV, calculate)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({1.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 2.0, 0.0});

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    EXPECT_NEAR(_value(angleCV, _simulationBox), M_PI / 2.0, 1e-12);

    _setPosition(arm3, {1.0, 1.0, 0.0});
    EXPECT_NEAR(_value(angleCV, _simulationBox), M_PI / 4.0, 1e-12);

    _setPosition(arm3, {-1.0, 0.0, 0.0});
    EXPECT_NEAR(_value(angleCV, _simulationBox), M_PI, 1e-12);

    _setPosition(arm3, {3.0, 0.0, 0.0});
    EXPECT_NEAR(_value(angleCV, _simulationBox), 0.0, 1e-12);

    // 120 degrees
    _setPosition(arm3, {-0.5, std::numbers::sqrt3 / 2.0, 0.0});
    EXPECT_NEAR(_value(angleCV, _simulationBox), 2.0 * M_PI / 3.0, 1e-12);
}

/**
 * @brief the value does not depend on the lengths of the arms or on the order
 * of the two arm atoms
 */
TEST_F(TestAngleCV, calculateDependsOnTheDirectionsOnly)
{
    auto *vertex = _addAtom({2.0, 3.0, 4.0});
    auto *arm2   = _addAtom({2.0 + 0.3, 3.0, 4.0});
    auto *arm3   = _addAtom({2.0, 3.0 + 0.1, 4.0});

    cv::AngleCV reference(
        CVLabel("reference"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    cv::AngleCV swapped(
        CVLabel("swapped"),
        std::monostate{},
        {vertex, arm3, arm2}
    );
    const auto value = _value(reference, _simulationBox);

    EXPECT_NEAR(value, M_PI / 2.0, 1e-12);
    EXPECT_NEAR(_value(swapped, _simulationBox), value, 1e-14);

    _setPosition(arm2, {2.0 + 3.0, 3.0, 4.0});
    _setPosition(arm3, {2.0, 3.0 + 7.0, 4.0});
    EXPECT_NEAR(_value(reference, _simulationBox), value, 1e-12);
}

/**
 * @brief the vertex is the first atom: the same three atoms give another
 * angle if another atom is the vertex
 */
TEST_F(TestAngleCV, calculateVertexIsTheFirstAtom)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({1.0, 0.0, 0.0});
    auto *atom3 = _addAtom({1.0, 1.0, 0.0});

    cv::AngleCV angle1(
        CVLabel("angle1"),
        std::monostate{},
        {atom1, atom2, atom3}
    );
    cv::AngleCV angle2(
        CVLabel("angle2"),
        std::monostate{},
        {atom2, atom1, atom3}
    );
    cv::AngleCV angle3(
        CVLabel("angle3"),
        std::monostate{},
        {atom3, atom1, atom2}
    );
    EXPECT_NEAR(_value(angle1, _simulationBox), M_PI / 4.0, 1e-12);
    EXPECT_NEAR(_value(angle2, _simulationBox), M_PI / 2.0, 1e-12);
    EXPECT_NEAR(_value(angle3, _simulationBox), M_PI / 4.0, 1e-12);
}

/**
 * @brief arms that are connected to the vertex through the boundary give the
 * same angle as the unwrapped geometry
 */
TEST_F(TestAngleCV, calculateUsesTheMinimumImage)
{
    auto *vertex = _addAtom({0.5, 0.5, 5.0});
    auto *arm2   = _addAtom({9.5, 0.5, 5.0});   // at (-0.5, 0.5, 5)
    auto *arm3   = _addAtom({0.5, 9.5, 5.0});   // at (0.5, -0.5, 5)

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    // directions (-1, 0, 0) and (0, -1, 0) from the vertex ... the unwrapped
    // arms are at (-1, 0, 0) and (0, -1, 0) relative to the vertex
    EXPECT_NEAR(_value(angleCV, _simulationBox), M_PI / 2.0, 1e-12);

    _setPosition(arm3, {9.5, 9.5, 5.0});
    EXPECT_NEAR(_value(angleCV, _simulationBox), M_PI / 4.0, 1e-12);
}

/**
 * @brief the difference is wrapped to the interval [-pi, pi]
 *
 * @details difference(value, target) is value - target, the sign that the
 * harmonic bias and the distance use: it is positive if the value is larger
 * than the target
 */
TEST_F(TestAngleCV, difference)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({1.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 1.0, 0.0});

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    EXPECT_NEAR(_differenceInRad(angleCV, 1.0, 0.25), 0.75, 1e-12);
    EXPECT_NEAR(_differenceInRad(angleCV, 0.25, 1.0), -0.75, 1e-12);
    EXPECT_NEAR(_differenceInRad(angleCV, 2.0, 2.0), 0.0, 1e-12);
    EXPECT_NEAR(_differenceInRad(angleCV, 3.0, 0.1), 2.9, 1e-12);

    // angles that differ by more than pi are wrapped
    EXPECT_NEAR(
        _differenceInRad(angleCV, 3.0 * M_PI / 4.0, -3.0 * M_PI / 4.0),
        -M_PI / 2.0,
        1e-12
    );
    EXPECT_NEAR(
        _differenceInRad(angleCV, -3.0 * M_PI / 4.0, 3.0 * M_PI / 4.0),
        M_PI / 2.0,
        1e-12
    );
}

/**
 * @brief the atoms are kept in the order of the constructor
 */
TEST_F(TestAngleCV, atoms)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({1.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 1.0, 0.0});

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    ASSERT_EQ(angleCV.get_atoms().size(), cv::AngleCV::nAtoms);
    EXPECT_EQ(cv::AngleCV::nAtoms, 3);
    EXPECT_EQ(angleCV.get_atoms()[0], vertex);
    EXPECT_EQ(angleCV.get_atoms()[1], arm2);
    EXPECT_EQ(angleCV.get_atoms()[2], arm3);
}

/**
 * @brief the description names the vertex and both arms
 */
TEST_F(TestAngleCV, describe)
{
    auto *vertex = _addAtom("OW", {0.0, 0.0, 0.0});
    auto *arm2   = _addAtom("HW1", {1.0, 0.0, 0.0});
    auto *arm3   = _addAtom("HW2", {0.0, 1.0, 0.0});

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    EXPECT_EQ(
        angleCV.describe(),
        R"(angleCV, Angle CV between atoms, vertex atom "OW", arm atoms "HW1" and "HW2")"
    );
}

/**
 * @brief a force along the angle bends the arms: for a right angle in the xy
 * plane the arms move along the other arm, perpendicular to their own bond
 */
TEST_F(TestAngleCV, applyBiasForceOnARightAngle)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({2.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 4.0, 0.0});

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    // E = 8 * angle, so F = -dE/dx = -8 * dangle/dx: the angle grows if the
    // arm at (2, 0, 0) moves towards -y and the arm at (0, 4, 0) towards -x,
    // so a positive slope of the energy pushes them towards +y and +x
    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 8.0 * kcal_per_mol / rad)
    );

    EXPECT_NEAR(_force(arm2, 0), 0.0, 1e-12);
    EXPECT_NEAR(_force(arm2, 1), 4.0, 1e-12);   // 8 / 2
    EXPECT_NEAR(_force(arm2, 2), 0.0, 1e-12);
    EXPECT_NEAR(_force(arm3, 0), 2.0, 1e-12);   // 8 / 4
    EXPECT_NEAR(_force(arm3, 1), 0.0, 1e-12);
    EXPECT_NEAR(_force(arm3, 2), 0.0, 1e-12);
    EXPECT_NEAR(_force(vertex, 0), -2.0, 1e-12);
    EXPECT_NEAR(_force(vertex, 1), -4.0, 1e-12);
    EXPECT_NEAR(_force(vertex, 2), 0.0, 1e-12);
}

/**
 * @brief no slope gives no force, the opposite slope the opposite force
 */
TEST_F(TestAngleCV, applyBiasForceIsLinearInTheSlope)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({1.3, 0.2, -0.4});
    auto *arm3   = _addAtom({-0.3, 1.1, 0.5});

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    const std::vector<molsys::Atom *> atoms{vertex, arm2, arm3};

    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 2.0 * kcal_per_mol / rad)
    );
    std::vector<double> reference;
    for (const auto *atom : atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            reference.push_back(_force(atom, axis));
        }
    }

    _resetForces(atoms);
    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, -4.0 * kcal_per_mol / rad)
    );
    std::size_t index = 0;
    for (const auto *atom : atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(_force(atom, axis), -2.0 * reference[index++], 1e-12);
        }
    }

    _resetForces(atoms);
    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 0.0 * kcal_per_mol / rad)
    );
    for (const auto *atom : atoms)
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
TEST_F(TestAngleCV, applyBiasForceAccumulates)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({2.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 4.0, 0.0});

    arm2->set_force(linalg::Vec3D{1.0, 1.0, 1.0} * kcal_per_mol / angstrom);

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );

    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 8.0 * kcal_per_mol / rad)
    );

    EXPECT_NEAR(_force(arm2, 0), 1.0, 1e-12);
    EXPECT_NEAR(_force(arm2, 1), 5.0, 1e-12);
    EXPECT_NEAR(_force(arm2, 2), 1.0, 1e-12);
}

/**
 * @brief straight and folded-back arms have no defined bending direction: no
 * force is applied instead of a division by zero
 */
TEST_F(TestAngleCV, applyBiasForceIsSkippedForCollinearAtoms)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({1.0, 0.0, 0.0});
    auto *arm3   = _addAtom({-2.0, 0.0, 0.0});

    const cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    const std::vector<molsys::Atom *> atoms{vertex, arm2, arm3};

    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 5.0 * kcal_per_mol / rad)
    );
    for (const auto *atom : atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_DOUBLE_EQ(_force(atom, axis), 0.0);
        }
    }

    _setPosition(arm3, {3.0, 0.0, 0.0});
    static_cast<void>(
        angleCV.applyBiasForce(_simulationBox, 5.0 * kcal_per_mol / rad)
    );
    for (const auto *atom : atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_DOUBLE_EQ(_force(atom, axis), 0.0);
        }
    }
}

/**
 * @brief the forces are minus the derivative of the energy with respect to
 * the positions: F = -dE/dCV * dCV/dx, for bent, nearly straight and wrapped
 * geometries, and the forces sum to zero
 */
TEST_F(TestAngleCV, applyBiasForceEqualsTheNumericalGradient)
{
    const std::vector<Geometry> geometries{
        {{{0.0, 0.0, 0.0}, {1.2, -0.7, 2.3}, {-0.4, 1.9, 0.6}}},
        {{{4.1, 5.2, 6.3}, {2.9, 1.1, 5.4}, {6.0, 4.2, 7.9}}},
        {{{5.0, 5.0, 5.0}, {6.0, 5.0, 5.0}, {5.0, 6.0, 5.0}}},
        {{{5.0, 5.0, 5.0}, {6.0, 5.0, 5.0}, {7.0, 5.0005, 5.0}}},
        {{{0.4, 5.0, 5.0}, {9.7, 4.0, 6.1}, {1.5, 4.5, 3.9}}},
        {{{9.9, 9.8, 0.1}, {0.2, 0.3, 9.6}, {9.1, 0.4, 0.9}}},
    };
    const auto slope = 2.9;

    for (const auto &geometry : geometries)
    {
        _simulationBox.get_atoms().clear();
        auto *vertex = _addAtom(geometry[0]);
        auto *arm2   = _addAtom(geometry[1]);
        auto *arm3   = _addAtom(geometry[2]);

        cv::AngleCV angleCV(
            CVLabel("angleCV"),
            std::monostate{},
            {vertex, arm2, arm3}
        );

        static_cast<void>(
            angleCV.applyBiasForce(_simulationBox, slope * kcal_per_mol / rad)
        );

        for (auto *atom : {vertex, arm2, arm3})
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto gradient = _derivative(
                    atom,
                    axis,
                    [&]() { return _value(angleCV, _simulationBox); }
                );

                EXPECT_NEAR(_force(atom, axis), -slope * gradient, 1e-6)
                    << atom->get_name() << " axis " << axis;
            }
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(
                _force(vertex, axis) + _force(arm2, axis) + _force(arm3, axis),
                0.0,
                1e-12
            );
        }
    }
}
