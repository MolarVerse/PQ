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
#include <vector>

#include "atom.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

using Position = std::array<double, 3>;
using Geometry = std::array<Position, 4>;

namespace
{
    Position subtract(const Position &first, const Position &second)
    {
        return {
            first[0] - second[0],
            first[1] - second[1],
            first[2] - second[2]
        };
    }

    double dotProduct(const Position &first, const Position &second)
    {
        return (first[0] * second[0]) + (first[1] * second[1]) +
               (first[2] * second[2]);
    }

    Position crossProduct(const Position &first, const Position &second)
    {
        return {
            (first[1] * second[2]) - (first[2] * second[1]),
            (first[2] * second[0]) - (first[0] * second[2]),
            (first[0] * second[1]) - (first[1] * second[0])
        };
    }

    /**
     * @brief the dihedral angle of four positions with the IUPAC sign: seen
     * along the bond from the second to the third atom, the angle is positive
     * if the bond to the fourth atom is turned clockwise against the bond to
     * the first atom
     */
    double iupacDihedral(const Geometry &geometry)
    {
        const auto bond1 = subtract(geometry[1], geometry[0]);
        const auto bond2 = subtract(geometry[2], geometry[1]);
        const auto bond3 = subtract(geometry[3], geometry[2]);

        const auto normal1 = crossProduct(bond1, bond2);
        const auto normal2 = crossProduct(bond2, bond3);

        const auto length2 = std::sqrt(dotProduct(bond2, bond2));

        return std::atan2(
            length2 * dotProduct(bond1, normal2),
            dotProduct(normal1, normal2)
        );
    }

    /**
     * @brief two bonded atoms on the z axis; the first atom is at -z and the
     * fourth atom is turned by the angle around the axis
     */
    Geometry rotatedAboutZ(double angleInRad)
    {
        return {{
            {1.0, 0.0, -1.0},
            {0.0, 0.0, 0.0},
            {0.0, 0.0, 1.5},
            {std::cos(angleInRad), std::sin(angleInRad), 2.5},
        }};
    }
}   // namespace

class TestDihedralCV : public TestCV
{
   protected:
    std::array<molsys::Atom *, 4> _atoms{};

    void _place(const Geometry &geometry);

    [[nodiscard]]
    cv::DihedralCV _makeCV() const;

    static double _value(
        cv::DihedralCV              &dihedralCV,
        const molsys::SimulationBox &simulationBox
    );

    static double _differenceInRad(
        cv::DihedralCV &dihedralCV,
        double          valueA,
        double          valueB
    );
};

void TestDihedralCV::_place(const Geometry &geometry)
{
    _simulationBox.get_atoms().clear();
    for (std::size_t index = 0; index < 4; ++index)
    {
        _atoms.at(index) = _addAtom(geometry.at(index));
    }
}

cv::DihedralCV TestDihedralCV::_makeCV() const
{
    return cv::DihedralCV{
        CVLabel("dihedralCV"),
        std::monostate{},
        {_atoms[0], _atoms[1], _atoms[2], _atoms[3]}
    };
}

double TestDihedralCV::_value(
    cv::DihedralCV              &dihedralCV,
    const molsys::SimulationBox &simulationBox
)
{
    // the positions may have changed since the last evaluation
    dihedralCV.clearCache();

    return dihedralCV.calculate(simulationBox).numerical_value_in(rad);
}

double TestDihedralCV::_differenceInRad(
    cv::DihedralCV &dihedralCV,
    double          valueA,
    double          valueB
)
{
    return dihedralCV.difference(valueA * rad, valueB * rad)
        .numerical_value_in(rad);
}

/**
 * @brief a rotation of the fourth atom about the bond of the central atoms
 * changes the value by the same angle, with the IUPAC sign
 */
TEST_F(TestDihedralCV, calculateOfARotation)
{
    for (const auto degrees :
         {0.0, 15.0, 60.0, 90.0, 120.0, 165.0, -15.0, -60.0, -90.0, -165.0})
    {
        const auto angleInRad = degrees * M_PI / 180.0;

        _place(rotatedAboutZ(angleInRad));
        auto dihedralCV = _makeCV();

        EXPECT_NEAR(_value(dihedralCV, _simulationBox), angleInRad, 1e-12)
            << degrees << " degrees";
    }
}

/**
 * @brief the trans arrangement is +-pi
 */
TEST_F(TestDihedralCV, calculateOfTrans)
{
    _place(rotatedAboutZ(M_PI));

    auto dihedralCV = _makeCV();

    EXPECT_NEAR(std::fabs(_value(dihedralCV, _simulationBox)), M_PI, 1e-12);
}

/**
 * @brief the value equals the IUPAC dihedral of independent code for many
 * geometries, also across the boundary
 */
TEST_F(TestDihedralCV, calculateEqualsTheIupacDihedral)
{
    const std::vector<Geometry> geometries{
        {{{0.0, 1.0, 0.0}, {1.3, 0.0, 0.2}, {1.9, 1.2, -0.3}, {3.1, 1.4, 0.9}}},
        {{{0.2, 1.0, 0.1},
          {0.0, 0.0, 0.0},
          {1.5, 0.1, -0.2},
          {1.9, -0.9, 0.8}}},
        {{{3.0, 3.0, 3.0}, {4.0, 3.5, 3.0}, {4.5, 4.5, 3.5}, {4.0, 5.5, 4.5}}},
        {{{4.0, 4.0, 4.0}, {5.0, 4.0, 4.0}, {5.5, 5.0, 4.0}, {6.5, 5.0, 3.0}}},
        {{{-1.0, 2.0, 0.5}, {0.0, 2.2, 0.0}, {1.0, 1.6, 0.3}, {1.4, 0.4, 1.1}}},
    };

    for (const auto &geometry : geometries)
    {
        _place(geometry);
        auto dihedralCV = _makeCV();

        EXPECT_NEAR(
            _value(dihedralCV, _simulationBox),
            iupacDihedral(geometry),
            1e-12
        );
    }
}

/**
 * @brief atoms that are connected through the boundary give the dihedral of
 * the unwrapped molecule
 */
TEST_F(TestDihedralCV, calculateUsesTheMinimumImage)
{
    // the rotated geometry, shifted so that the first atom is on the other
    // side of the boundary
    auto geometry = rotatedAboutZ(M_PI / 3.0);
    for (auto &position : geometry)
    {
        position[0] += 5.0;
        position[1] += 5.0;
        position[2] += 5.0;
    }
    _place(geometry);
    auto       dihedralCV = _makeCV();
    const auto reference  = _value(dihedralCV, _simulationBox);

    EXPECT_NEAR(reference, M_PI / 3.0, 1e-12);

    // the second and third atoms now sit across the x boundary
    geometry[1][0] += BOX_EDGE;
    geometry[2][0] -= BOX_EDGE;
    _place(geometry);

    EXPECT_NEAR(_value(dihedralCV, _simulationBox), reference, 1e-12);
}

/**
 * @brief the difference is wrapped to the interval [-pi, pi]
 *
 * @details difference(value, target) is value - target, the sign that the
 * harmonic bias and the distance use: it is positive if the value is larger
 * than the target, and a dihedral that crosses +-pi is a small step
 */
TEST_F(TestDihedralCV, difference)
{
    _place(rotatedAboutZ(0.3));
    auto dihedralCV = _makeCV();

    EXPECT_NEAR(_differenceInRad(dihedralCV, 1.0, 0.25), 0.75, 1e-12);
    EXPECT_NEAR(_differenceInRad(dihedralCV, 0.25, 1.0), -0.75, 1e-12);
    EXPECT_NEAR(_differenceInRad(dihedralCV, -1.0, 0.5), -1.5, 1e-12);
    EXPECT_NEAR(_differenceInRad(dihedralCV, 2.0, 2.0), 0.0, 1e-12);

    // 170 degrees and -170 degrees are 20 degrees apart, not 340
    const auto tenDegrees = 10.0 * M_PI / 180.0;
    EXPECT_NEAR(
        _differenceInRad(dihedralCV, M_PI - tenDegrees, -M_PI + tenDegrees),
        -2.0 * tenDegrees,
        1e-12
    );
    EXPECT_NEAR(
        _differenceInRad(dihedralCV, -M_PI + tenDegrees, M_PI - tenDegrees),
        2.0 * tenDegrees,
        1e-12
    );
}

/**
 * @brief the atoms are kept in the order of the constructor
 */
TEST_F(TestDihedralCV, atoms)
{
    _place(rotatedAboutZ(0.3));
    const auto dihedralCV = _makeCV();

    ASSERT_EQ(dihedralCV.get_atoms().size(), cv::DihedralCV::nAtoms);
    EXPECT_EQ(cv::DihedralCV::nAtoms, 4);
    for (std::size_t index = 0; index < 4; ++index)
    {
        EXPECT_EQ(dihedralCV.get_atoms()[index], _atoms.at(index));
    }
}

/**
 * @brief the description names all four atoms in order
 */
TEST_F(TestDihedralCV, describe)
{
    auto *atom1 = _addAtom("C1", {1.0, 0.0, -1.0});
    auto *atom2 = _addAtom("C2", {0.0, 0.0, 0.0});
    auto *atom3 = _addAtom("C3", {0.0, 0.0, 1.5});
    auto *atom4 = _addAtom("C4", {1.0, 0.0, 2.5});

    const cv::DihedralCV dihedralCV(
        CVLabel("dihedralCV"),
        std::monostate{},
        {atom1, atom2, atom3, atom4}
    );

    EXPECT_EQ(
        dihedralCV.describe(),
        R"(dihedralCV, dihedral CV between atoms "C1"-"C2"-"C3"-"C4")"
    );
}

/**
 * @brief a force on a rotated geometry turns the end atoms about the central
 * bond: the central atoms get opposite forces that compensate the moment
 */
TEST_F(TestDihedralCV, applyBiasForceOnARotation)
{
    _place(rotatedAboutZ(M_PI / 2.0));
    const auto dihedralCV = _makeCV();

    // E = 6 * phi: the force is -6 * dphi/dx. The dihedral is the angle of
    // the fourth atom minus the angle of the first atom about the axis, both
    // counted counterclockwise seen from +z. The fourth atom at (0, 1, 2.5)
    // lowers the dihedral by moving along +x, the first atom at (1, 0, -1)
    // by moving along +y; both are 1 Angstrom from the axis, so the forces
    // are 6 / 1 and their moments about the axis cancel
    static_cast<void>(
        dihedralCV.applyBiasForce(_simulationBox, 6.0 * kcal_per_mol / rad)
    );

    EXPECT_NEAR(_force(_atoms[3], 0), 6.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[3], 1), 0.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[3], 2), 0.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[0], 0), 0.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[0], 1), 6.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[0], 2), 0.0, 1e-10);
}

/**
 * @brief no slope gives no force, the opposite slope the opposite force
 */
TEST_F(TestDihedralCV, applyBiasForceIsLinearInTheSlope)
{
    _place({{
        {0.0, 1.0, 0.0},
        {1.3, 0.0, 0.2},
        {1.9, 1.2, -0.3},
        {3.1, 1.4, 0.9},
    }});
    const auto                        dihedralCV = _makeCV();
    const std::vector<molsys::Atom *> atoms(_atoms.begin(), _atoms.end());

    static_cast<void>(
        dihedralCV.applyBiasForce(_simulationBox, 2.0 * kcal_per_mol / rad)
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
        dihedralCV.applyBiasForce(_simulationBox, -4.0 * kcal_per_mol / rad)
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
        dihedralCV.applyBiasForce(_simulationBox, 0.0 * kcal_per_mol / rad)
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
TEST_F(TestDihedralCV, applyBiasForceAccumulates)
{
    _place(rotatedAboutZ(M_PI / 2.0));
    _atoms[3]->set_force(
        linalg::Vec3D{1.0, 2.0, 3.0} * kcal_per_mol / angstrom
    );
    const auto dihedralCV = _makeCV();

    static_cast<void>(
        dihedralCV.applyBiasForce(_simulationBox, 6.0 * kcal_per_mol / rad)
    );

    EXPECT_NEAR(_force(_atoms[3], 0), 7.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[3], 1), 2.0, 1e-10);
    EXPECT_NEAR(_force(_atoms[3], 2), 3.0, 1e-10);
}

/**
 * @brief the forces are minus the derivative of the energy with respect to
 * the positions: F = -dE/dCV * dCV/dx, for several geometries including
 * molecules that are wrapped by the boundary; the forces sum to zero and do
 * not exert a torque
 */
TEST_F(TestDihedralCV, applyBiasForceEqualsTheNumericalGradient)
{
    const std::vector<Geometry> geometries{
        {{{0.0, 1.0, 0.0}, {1.3, 0.0, 0.2}, {1.9, 1.2, -0.3}, {3.1, 1.4, 0.9}}},
        {{{0.2, 1.0, 0.1},
          {0.0, 0.0, 0.0},
          {1.5, 0.1, -0.2},
          {1.9, -0.9, 0.8}}},
        {{{3.0, 3.0, 3.0}, {4.0, 3.5, 3.0}, {4.5, 4.5, 3.5}, {4.0, 5.5, 4.5}}},
        {{{0.4, 5.0, 5.0}, {9.6, 5.4, 5.3}, {8.7, 6.2, 5.9}, {8.9, 7.1, 4.9}}},
        {{{9.9, 9.8, 0.1}, {0.2, 0.3, 9.6}, {1.1, 0.9, 9.3}, {1.4, 1.9, 0.2}}},
    };
    const auto slope = 1.7;

    for (const auto &geometry : geometries)
    {
        _place(geometry);
        auto dihedralCV = _makeCV();

        static_cast<void>(dihedralCV.applyBiasForce(
            _simulationBox,
            slope * kcal_per_mol / rad
        ));

        for (auto *atom : _atoms)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto gradient = _derivative(
                    atom,
                    axis,
                    [&]() { return _value(dihedralCV, _simulationBox); }
                );

                EXPECT_NEAR(_force(atom, axis), -slope * gradient, 1e-6)
                    << atom->get_name() << " axis " << axis;
            }
        }

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double sum = 0.0;
            for (const auto *atom : _atoms)
            {
                sum += _force(atom, axis);
            }
            EXPECT_NEAR(sum, 0.0, 1e-10);
        }
    }
}

/**
 * @brief the forces of a dihedral without periodic images have no moment:
 * rotating the whole molecule costs no energy
 */
TEST_F(TestDihedralCV, applyBiasForceHasNoTorque)
{
    _place({{
        {0.0, 1.0, 0.0},
        {1.3, 0.0, 0.2},
        {1.9, 1.2, -0.3},
        {3.1, 1.4, 0.9},
    }});
    const auto dihedralCV = _makeCV();

    static_cast<void>(
        dihedralCV.applyBiasForce(_simulationBox, 2.3 * kcal_per_mol / rad)
    );

    Position torque{0.0, 0.0, 0.0};
    for (const auto *atom : _atoms)
    {
        const auto     position = atom->get_position();
        const Position lever{
            position[0].numerical_value_in(angstrom),
            position[1].numerical_value_in(angstrom),
            position[2].numerical_value_in(angstrom)
        };
        const Position force{_force(atom, 0), _force(atom, 1), _force(atom, 2)};
        const auto     moment = crossProduct(lever, force);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            torque.at(axis) += moment.at(axis);
        }
    }

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        EXPECT_NEAR(torque.at(axis), 0.0, 1e-10);
    }
}

/**
 * @brief the dihedral of three atoms on a line is undefined: the bias must
 * not turn the forces into NaN, which would spread through the simulation
 */
TEST_F(TestDihedralCV, applyBiasForceIsFiniteForCollinearAtoms)
{
    _place({{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {2.0, 0.0, 0.0},
        {2.0, 1.0, 0.0},
    }});
    const auto dihedralCV = _makeCV();

    static_cast<void>(
        dihedralCV.applyBiasForce(_simulationBox, 2.3 * kcal_per_mol / rad)
    );

    for (const auto *atom : _atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_TRUE(std::isfinite(_force(atom, axis)));
        }
    }
}
