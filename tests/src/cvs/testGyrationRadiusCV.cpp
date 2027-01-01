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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include "atom.hpp"
#include "cvForceCheck.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

using Position = std::array<double, 3>;

/**
 * @class TestGyrationRadiusCV
 *
 * @brief radius of gyration against analytic values
 */
class TestGyrationRadiusCV : public TestCV
{
   protected:
    std::vector<molsys::Atom *> _atoms;

    molsys::Atom *_add(const Position &position, double massInGPerMol);

    static cv::GyrationRadiusCV _makeCV(
        const std::vector<molsys::Atom *> &atoms,
        bool                               massWeighted
    );

    static void _translate(molsys::Atom *atom, double direction);

    [[nodiscard]] double _value(cv::GyrationRadiusCV gyrationCV) const;

    /**
     * @brief per-atom forces for dE/dRg = 1
     */
    [[nodiscard]] std::vector<Position> _forces(
        cv::GyrationRadiusCV              &gyrationCV,
        const std::vector<molsys::Atom *> &atoms
    ) const;
};

molsys::Atom *TestGyrationRadiusCV::_add(
    const Position &position,
    double          massInGPerMol
)
{
    auto *atom = _addAtom(position);
    atom->set_mass(massInGPerMol * g_per_mol);
    _atoms.push_back(atom);

    return atom;
}

cv::GyrationRadiusCV TestGyrationRadiusCV::_makeCV(
    const std::vector<molsys::Atom *> &atoms,
    bool                               massWeighted
)
{
    return {CVLabel("rg"), cv::MassWeightedSettings{massWeighted}, atoms};
}

void TestGyrationRadiusCV::_translate(molsys::Atom *atom, double direction)
{
    const std::array<double, 3> shift = {1.3, -0.7, 2.2};

    auto position = atom->get_position();
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        position[axis] += direction * shift.at(axis) * angstrom;
    }
    atom->set_position(position);
}

double TestGyrationRadiusCV::_value(cv::GyrationRadiusCV gyrationCV) const
{
    return cvtest::freshValue(gyrationCV, _simulationBox);
}

std::vector<Position> TestGyrationRadiusCV::_forces(
    cv::GyrationRadiusCV              &gyrationCV,
    const std::vector<molsys::Atom *> &atoms
) const
{
    _resetForces(atoms);
    gyrationCV.clearCache();
    static_cast<void>(
        gyrationCV.applyBiasForce(_simulationBox, cvtest::unitSlope<Pos>())
    );
    gyrationCV.clearCache();

    std::vector<Position> forces;
    forces.reserve(atoms.size());
    for (const auto *atom : atoms)
    {
        forces.push_back({_force(atom, 0), _force(atom, 1), _force(atom, 2)});
    }

    return forces;
}

TEST_F(TestGyrationRadiusCV, twoEqualMassesGiveHalfTheDistance)
{
    _add({3.0, 4.0, 5.0}, 12.0);
    _add({3.0, 4.0, 7.5}, 12.0);

    EXPECT_NEAR(_value(_makeCV(_atoms, true)), 1.25, 1e-12);
    EXPECT_NEAR(_value(_makeCV(_atoms, false)), 1.25, 1e-12);
}

TEST_F(TestGyrationRadiusCV, twoUnequalMasses)
{
    const double firstMass  = 1.0;
    const double secondMass = 3.0;
    const double distance   = 2.0;

    _add({3.0, 4.0, 5.0}, firstMass);
    _add({3.0, 4.0, 5.0 + distance}, secondMass);

    const double total = firstMass + secondMass;
    const double expectedWeighted =
        std::sqrt(firstMass * secondMass * distance * distance) / total;

    EXPECT_NEAR(_value(_makeCV(_atoms, true)), expectedWeighted, 1e-12);

    EXPECT_NEAR(_value(_makeCV(_atoms, false)), distance / 2.0, 1e-12);
    EXPECT_GT(
        std::abs(_value(_makeCV(_atoms, false)) - expectedWeighted),
        1e-3
    );
}

TEST_F(TestGyrationRadiusCV, cube)
{
    const double edge = 2.0;
    for (const double xPos : {0.0, edge})
    {
        for (const double yPos : {0.0, edge})
        {
            for (const double zPos : {0.0, edge})
            {
                _add({3.0 + xPos, 3.0 + yPos, 3.0 + zPos}, 1.0);
            }
        }
    }

    const double expected = edge * std::numbers::sqrt3 / 2.0;

    EXPECT_NEAR(_value(_makeCV(_atoms, true)), expected, 1e-12);
    EXPECT_NEAR(_value(_makeCV(_atoms, false)), expected, 1e-12);
}

TEST_F(TestGyrationRadiusCV, regularPolygonHasItsCircumradius)
{
    const double      radius  = 1.7;
    const std::size_t corners = 7;

    for (std::size_t corner = 0; corner < corners; ++corner)
    {
        const double phase = 2.0 * std::numbers::pi *
                             static_cast<double>(corner) /
                             static_cast<double>(corners);
        _add(
            {5.0 + (radius * std::cos(phase)),
             5.0 + (radius * std::sin(phase)),
             5.0},
            2.0
        );
    }

    EXPECT_NEAR(_value(_makeCV(_atoms, true)), radius, 1e-12);
    EXPECT_NEAR(_value(_makeCV(_atoms, false)), radius, 1e-12);
}

TEST_F(TestGyrationRadiusCV, translationDoesNotChangeValueNorForces)
{
    _add({2.1, 3.3, 4.2}, 1.0);
    _add({3.4, 2.2, 5.1}, 4.0);
    _add({4.9, 3.0, 4.4}, 2.0);

    for (const bool massWeighted : {true, false})
    {
        auto gyrationCV = _makeCV(_atoms, massWeighted);

        const auto valueBefore  = _value(gyrationCV);
        const auto forcesBefore = _forces(gyrationCV, _atoms);

        for (auto *atom : _atoms)
        {
            _translate(atom, +1.0);
        }

        EXPECT_NEAR(_value(gyrationCV), valueBefore, 1e-10);

        const auto forcesAfter = _forces(gyrationCV, _atoms);
        for (std::size_t atomIndex = 0; atomIndex < _atoms.size(); ++atomIndex)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                EXPECT_NEAR(
                    forcesAfter[atomIndex].at(axis),
                    forcesBefore[atomIndex].at(axis),
                    1e-10
                );
            }
        }

        for (auto *atom : _atoms)
        {
            _translate(atom, -1.0);
        }
    }
}

TEST_F(TestGyrationRadiusCV, netForceVanishes)
{
    _add({2.1, 3.3, 4.2}, 1.0);
    _add({3.4, 2.2, 5.1}, 4.0);
    _add({4.9, 3.0, 4.4}, 2.0);
    _add({5.6, 4.1, 5.3}, 7.0);

    for (const bool massWeighted : {true, false})
    {
        auto       gyrationCV = _makeCV(_atoms, massWeighted);
        const auto forces     = _forces(gyrationCV, _atoms);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double sum = 0.0;
            for (const auto &force : forces)
            {
                sum += force.at(axis);
            }

            EXPECT_NEAR(sum, 0.0, 1e-12);
        }
    }
}

/**
 * @brief the value and the forces do not depend on which atom is listed first
 */
TEST_F(TestGyrationRadiusCV, independentOfTheReferenceAtom)
{
    _add({2.1, 3.3, 4.2}, 1.0);
    _add({3.4, 2.2, 5.1}, 4.0);
    _add({4.9, 3.0, 4.4}, 2.0);
    _add({5.6, 4.1, 5.3}, 7.0);

    for (const bool massWeighted : {true, false})
    {
        auto       reference      = _makeCV(_atoms, massWeighted);
        const auto referenceValue = _value(reference);
        const auto referenceForce = _forces(reference, _atoms);

        for (std::size_t shift = 1; shift < _atoms.size(); ++shift)
        {
            auto reordered = _atoms;
            std::ranges::rotate(
                reordered,
                reordered.begin() + static_cast<std::ptrdiff_t>(shift)
            );

            auto other = _makeCV(reordered, massWeighted);

            EXPECT_NEAR(_value(other), referenceValue, 1e-12);

            static_cast<void>(_forces(other, _atoms));
            for (std::size_t atomIndex = 0; atomIndex < _atoms.size();
                 ++atomIndex)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    EXPECT_NEAR(
                        _force(_atoms[atomIndex], axis),
                        referenceForce[atomIndex].at(axis),
                        1e-12
                    );
                }
            }
        }
    }
}

/**
 * @brief a group across the periodic boundary has the radius of the same group
 * in one piece
 */
TEST_F(TestGyrationRadiusCV, periodicImages)
{
    _add({9.5, 5.0, 5.0}, 1.0);
    _add({0.5, 5.0, 5.0}, 3.0);
    _add({9.9, 5.8, 5.0}, 2.0);

    const auto wrappedWeighted    = _value(_makeCV(_atoms, true));
    const auto wrappedGeometrical = _value(_makeCV(_atoms, false));

    _setPosition(_atoms[0], {4.5, 5.0, 5.0});
    _setPosition(_atoms[1], {5.5, 5.0, 5.0});
    _setPosition(_atoms[2], {4.9, 5.8, 5.0});

    EXPECT_NEAR(_value(_makeCV(_atoms, true)), wrappedWeighted, 1e-10);
    EXPECT_NEAR(_value(_makeCV(_atoms, false)), wrappedGeometrical, 1e-10);
}

TEST_F(TestGyrationRadiusCV, atomsAtTheSamePositionGiveZeroWithoutForce)
{
    _add({3.0, 4.0, 5.0}, 1.0);
    _add({3.0, 4.0, 5.0}, 4.0);
    _add({3.0, 4.0, 5.0}, 2.0);

    for (const bool massWeighted : {true, false})
    {
        auto gyrationCV = _makeCV(_atoms, massWeighted);

        EXPECT_EQ(_value(gyrationCV), 0.0);

        for (const auto &force : _forces(gyrationCV, _atoms))
        {
            for (const auto component : force)
            {
                EXPECT_EQ(component, 0.0);
            }
        }
    }
}

/**
 * @brief the virial of the bias force is the sum of the distance of every atom
 * to the first one times its force, for few atoms and for a group that does
 * not fit on the stack
 */
TEST_F(TestGyrationRadiusCV, virialIsTheSumOfDistanceTimesForce)
{
    _add({1.0, 2.0, 3.0}, 12.0);
    _add({2.5, 2.2, 3.1}, 1.0);
    _add({1.4, 3.9, 2.6}, 16.0);
    _add({0.3, 1.1, 4.2}, 14.0);
    _add({2.2, 3.3, 4.4}, 1.0);
    _add({1.9, 0.8, 2.1}, 12.0);

    for (const std::size_t nAtoms :
         {std::size_t{2}, std::size_t{3}, _atoms.size()})
    {
        const std::vector<molsys::Atom *> atoms(
            _atoms.begin(),
            _atoms.begin() + static_cast<std::ptrdiff_t>(nAtoms)
        );

        auto gyrationCV = _makeCV(atoms, false);

        _resetForces(atoms);
        gyrationCV.clearCache();
        const auto virial =
            gyrationCV.applyBiasForce(_simulationBox, cvtest::unitSlope<Pos>());

        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                double expected = 0.0;
                for (std::size_t atomIndex = 1; atomIndex < nAtoms; ++atomIndex)
                {
                    const auto distance =
                        atoms[atomIndex]->get_position()[row] -
                        atoms[0]->get_position()[row];
                    expected +=
                        distance.numerical_value_in(angstrom) *
                        atoms[atomIndex]
                            ->get_force()[column]
                            .numerical_value_in(kcal_per_mol / angstrom);
                }

                EXPECT_NEAR(
                    virial[row][column].numerical_value_in(kcal_per_mol),
                    expected,
                    1e-10
                );
            }
        }
    }
}
