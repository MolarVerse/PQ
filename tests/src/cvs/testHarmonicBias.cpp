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
#include <functional>
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvs/bias/harmonicBias.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    /**
     * @brief an angle difference mapped to [-pi, pi]
     */
    double wrap(double angleInRad)
    {
        while (angleInRad > M_PI)
        {
            angleInRad -= 2.0 * M_PI;
        }
        while (angleInRad < -M_PI)
        {
            angleInRad += 2.0 * M_PI;
        }

        return angleInRad;
    }
}   // namespace

class TestHarmonicBias : public TestCV
{
   protected:
    /**
     * @brief checks that the forces of a bias are minus the derivative of its
     * energy with respect to every coordinate of every atom
     *
     */
    static void _expectForcesEqualMinusTheGradient(
        const std::vector<molsys::Atom *> &atoms,
        const std::function<double()>     &energy,
        double                             tolerance
    );

    static void _expectForcesEqualMinusTheGradient(
        const std::vector<molsys::Atom *> &atoms,
        const std::function<double()>     &energy
    );
};

void TestHarmonicBias::_expectForcesEqualMinusTheGradient(
    const std::vector<molsys::Atom *> &atoms,
    const std::function<double()>     &energy,
    double                             tolerance
)
{
    for (auto *atom : atoms)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(
                _force(atom, axis),
                -_derivative(atom, axis, energy),
                tolerance
            ) << atom->get_name()
              << " axis " << axis;
        }
    }
}

void TestHarmonicBias::_expectForcesEqualMinusTheGradient(
    const std::vector<molsys::Atom *> &atoms,
    const std::function<double()>     &energy
)
{
    _expectForcesEqualMinusTheGradient(atoms, energy, 1e-6);
}

/**
 * @brief the distance bias has the energy k / 2 (d - target)^2 and pulls the
 * atoms towards the target distance
 */
TEST_F(TestHarmonicBias, distanceAboveTheTarget)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({3.0, 4.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );
    cv::HarmonicBias<Distance> bias(
        distanceCV,
        3.0 * angstrom,
        4.0 * kcal_per_mol / (angstrom * angstrom)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    // d = 5, delta = 2: E = 0.5 * 4 * 4 = 8, |F| = k * delta = 8
    EXPECT_NEAR(energy.numerical_value_in(kcal_per_mol), 8.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 0), 4.8, 1e-12);
    EXPECT_NEAR(_force(atom1, 1), 6.4, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), -4.8, 1e-12);
    EXPECT_NEAR(_force(atom2, 1), -6.4, 1e-12);
}

/**
 * @brief below the target the atoms are pushed apart
 */
TEST_F(TestHarmonicBias, distanceBelowTheTarget)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({3.0, 4.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );
    cv::HarmonicBias<Distance> bias(
        distanceCV,
        6.0 * angstrom,
        4.0 * kcal_per_mol / (angstrom * angstrom)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    // delta = -1: E = 2, |F| = 4, directed away from the other atom
    EXPECT_NEAR(energy.numerical_value_in(kcal_per_mol), 2.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 0), -2.4, 1e-12);
    EXPECT_NEAR(_force(atom1, 1), -3.2, 1e-12);
    EXPECT_NEAR(_force(atom2, 0), 2.4, 1e-12);
    EXPECT_NEAR(_force(atom2, 1), 3.2, 1e-12);
}

/**
 * @brief at the target there is neither energy nor force
 */
TEST_F(TestHarmonicBias, distanceAtTheTarget)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({3.0, 4.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );
    cv::HarmonicBias<Distance> bias(
        distanceCV,
        5.0 * angstrom,
        4.0 * kcal_per_mol / (angstrom * angstrom)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    EXPECT_NEAR(energy.numerical_value_in(kcal_per_mol), 0.0, 1e-12);
    for (const auto *atom : {atom1, atom2})
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(_force(atom, axis), 0.0, 1e-12);
        }
    }
}

/**
 * @brief the energy scales with the force constant and the square of the
 * deviation, a zero force constant switches the bias off
 */
TEST_F(TestHarmonicBias, distanceScaling)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );

    const auto energyOf = [&](double target, double forceConstant)
    {
        cv::HarmonicBias<Distance> bias(
            distanceCV,
            target * angstrom,
            forceConstant * kcal_per_mol / (angstrom * angstrom)
        );
        const auto energy = bias.evaluate(_simulationBox).first;
        _resetForces({atom1, atom2});

        return energy.numerical_value_in(kcal_per_mol);
    };

    EXPECT_NEAR(energyOf(1.0, 2.0), 1.0, 1e-12);
    EXPECT_NEAR(energyOf(1.0, 4.0), 2.0, 1e-12);
    EXPECT_NEAR(energyOf(0.0, 2.0), 4.0, 1e-12);
    EXPECT_NEAR(energyOf(4.0, 2.0), 4.0, 1e-12);   // symmetric in the sign
    EXPECT_NEAR(energyOf(1.0, 0.0), 0.0, 1e-12);
}

/**
 * @brief the distance bias forces are minus the gradient of its energy, also
 * across the boundary
 */
TEST_F(TestHarmonicBias, distanceForcesEqualMinusTheGradient)
{
    const std::vector<std::array<std::array<double, 3>, 2>> geometries{
        {{{0.0, 0.0, 0.0}, {1.2, -0.7, 2.3}}},
        {{{0.4, 5.0, 5.0}, {9.7, 4.0, 6.1}}},
        {{{3.0, 3.0, 3.0}, {3.0, 3.0, 6.5}}},
    };
    const auto target        = 2.1;
    const auto forceConstant = 5.5;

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
        cv::HarmonicBias<Distance> bias(
            distanceCV,
            target * angstrom,
            forceConstant * kcal_per_mol / (angstrom * angstrom)
        );

        const auto energyFormula = [&]()
        {
            distanceCV.clearCache();
            const auto distance = distanceCV.calculate(_simulationBox)
                                      .numerical_value_in(angstrom);

            return 0.5 * forceConstant * (distance - target) *
                   (distance - target);
        };
        const auto energy = bias.evaluate(_simulationBox).first;

        EXPECT_NEAR(
            energy.numerical_value_in(kcal_per_mol),
            energyFormula(),
            1e-12
        );
        _expectForcesEqualMinusTheGradient({atom1, atom2}, energyFormula);
    }
}

/**
 * @brief the angle bias has the energy k / 2 (angle - target)^2: above the
 * target the forces close the angle, below the target they open it
 */
TEST_F(TestHarmonicBias, angleForcesEqualMinusTheGradient)
{
    const std::vector<std::array<std::array<double, 3>, 3>> geometries{
        {{{0.0, 0.0, 0.0}, {1.2, -0.7, 2.3}, {-0.4, 1.9, 0.6}}},
        {{{5.0, 5.0, 5.0}, {6.0, 5.0, 5.0}, {5.0, 6.0, 5.0}}},
        {{{0.4, 5.0, 5.0}, {9.7, 4.0, 6.1}, {1.5, 4.5, 3.9}}},
    };
    const auto forceConstant = 6.5;

    // targets below and above the current angle
    for (const auto &geometry : geometries)
    {
        for (const auto targetInDeg : {20.0, 60.0, 120.0, 170.0})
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
            cv::HarmonicBias<Angle> bias(
                angleCV,
                targetInDeg * deg,
                forceConstant * kcal_per_mol / (rad * rad)
            );

            const auto target        = targetInDeg * M_PI / 180.0;
            const auto energyFormula = [&]()
            {
                angleCV.clearCache();
                const auto value =
                    angleCV.calculate(_simulationBox).numerical_value_in(rad);

                return 0.5 * forceConstant * (value - target) *
                       (value - target);
            };
            const auto energy = bias.evaluate(_simulationBox).first;

            EXPECT_NEAR(
                energy.numerical_value_in(kcal_per_mol),
                energyFormula(),
                1e-12
            ) << "target "
              << targetInDeg;
            _expectForcesEqualMinusTheGradient(
                {vertex, arm2, arm3},
                energyFormula
            );
        }
    }
}

/**
 * @brief an angle that is larger than the target is closed by the bias
 */
TEST_F(TestHarmonicBias, angleAboveTheTargetIsClosed)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({2.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 4.0, 0.0});

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    cv::HarmonicBias<Angle> bias(
        angleCV,
        60.0 * deg,
        3.0 * kcal_per_mol / (rad * rad)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    const auto delta = M_PI / 2.0 - M_PI / 3.0;
    EXPECT_NEAR(
        energy.numerical_value_in(kcal_per_mol),
        0.5 * 3.0 * delta * delta,
        1e-12
    );

    // 90 degrees to 60 degrees: the arm along +x moves towards +y (towards
    // the other arm), the arm along +y moves towards +x
    EXPECT_GT(_force(arm2, 1), 0.0);
    EXPECT_GT(_force(arm3, 0), 0.0);
}

/**
 * @brief an angle that is smaller than the target is opened by the bias
 */
TEST_F(TestHarmonicBias, angleBelowTheTargetIsOpened)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({2.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 4.0, 0.0});

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    cv::HarmonicBias<Angle> bias(
        angleCV,
        120.0 * deg,
        3.0 * kcal_per_mol / (rad * rad)
    );

    static_cast<void>(bias.evaluate(_simulationBox));

    EXPECT_LT(_force(arm2, 1), 0.0);
    EXPECT_LT(_force(arm3, 0), 0.0);
}

/**
 * @brief at the target angle there is neither energy nor force
 */
TEST_F(TestHarmonicBias, angleAtTheTarget)
{
    auto *vertex = _addAtom({0.0, 0.0, 0.0});
    auto *arm2   = _addAtom({2.0, 0.0, 0.0});
    auto *arm3   = _addAtom({0.0, 4.0, 0.0});

    cv::AngleCV angleCV(
        CVLabel("angleCV"),
        std::monostate{},
        {vertex, arm2, arm3}
    );
    cv::HarmonicBias<Angle> bias(
        angleCV,
        90.0 * deg,
        3.0 * kcal_per_mol / (rad * rad)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    EXPECT_NEAR(energy.numerical_value_in(kcal_per_mol), 0.0, 1e-12);
    for (const auto *atom : {vertex, arm2, arm3})
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(_force(atom, axis), 0.0, 1e-12);
        }
    }
}

/**
 * @brief the dihedral bias forces are minus the gradient of its energy, with
 * targets on both sides, including targets across +-pi
 */
TEST_F(TestHarmonicBias, dihedralForcesEqualMinusTheGradient)
{
    const std::vector<std::array<std::array<double, 3>, 4>> geometries{
        {{{0.0, 1.0, 0.0}, {1.3, 0.0, 0.2}, {1.9, 1.2, -0.3}, {3.1, 1.4, 0.9}}},
        {{{0.4, 5.0, 5.0}, {9.6, 5.4, 5.3}, {8.7, 6.2, 5.9}, {8.9, 7.1, 4.9}}},
    };
    const auto forceConstant = 4.5;

    for (const auto &geometry : geometries)
    {
        for (const auto targetInDeg :
             {-170.0, -90.0, -10.0, 0.0, 25.0, 90.0, 179.0})
        {
            _simulationBox.get_atoms().clear();
            auto *atom1 = _addAtom(geometry[0]);
            auto *atom2 = _addAtom(geometry[1]);
            auto *atom3 = _addAtom(geometry[2]);
            auto *atom4 = _addAtom(geometry[3]);

            cv::DihedralCV dihedralCV(
                CVLabel("dihedralCV"),
                std::monostate{},
                {atom1, atom2, atom3, atom4}
            );
            cv::HarmonicBias<Angle> bias(
                dihedralCV,
                targetInDeg * deg,
                forceConstant * kcal_per_mol / (rad * rad)
            );

            const auto target        = targetInDeg * M_PI / 180.0;
            const auto energyFormula = [&]()
            {
                dihedralCV.clearCache();
                const auto value = dihedralCV.calculate(_simulationBox)
                                       .numerical_value_in(rad);
                const auto delta = wrap(value - target);

                return 0.5 * forceConstant * delta * delta;
            };
            const auto energy = bias.evaluate(_simulationBox).first;

            EXPECT_NEAR(
                energy.numerical_value_in(kcal_per_mol),
                energyFormula(),
                1e-12
            ) << "target "
              << targetInDeg;
            _expectForcesEqualMinusTheGradient(
                {atom1, atom2, atom3, atom4},
                energyFormula
            );
        }
    }
}

/**
 * @brief a dihedral near +pi and a target near -pi are close to each other:
 * the energy is that of the short way round
 */
TEST_F(TestHarmonicBias, dihedralAcrossThePeriodicBoundary)
{
    const auto valueInRad = 170.0 * M_PI / 180.0;

    auto *atom1 = _addAtom({1.0, 0.0, -1.0});
    auto *atom2 = _addAtom({0.0, 0.0, 0.0});
    auto *atom3 = _addAtom({0.0, 0.0, 1.5});
    auto *atom4 = _addAtom({std::cos(valueInRad), std::sin(valueInRad), 2.5});

    cv::DihedralCV dihedralCV(
        CVLabel("dihedralCV"),
        std::monostate{},
        {atom1, atom2, atom3, atom4}
    );
    cv::HarmonicBias<Angle> bias(
        dihedralCV,
        -170.0 * deg,
        2.0 * kcal_per_mol / (rad * rad)
    );

    const auto energy = bias.evaluate(_simulationBox).first;

    const auto shortWay = 20.0 * M_PI / 180.0;
    EXPECT_NEAR(
        energy.numerical_value_in(kcal_per_mol),
        0.5 * 2.0 * shortWay * shortWay,
        1e-12
    );

    // the atoms are turned the short way: the dihedral is increased towards
    // +180 and wraps to -170, so the fourth atom moves towards larger angles
    // about the axis, that is towards -x at +y
    EXPECT_NEAR(
        _force(atom4, 0),
        -2.0 * shortWay * std::sin(valueInRad),
        1e-10
    );
    EXPECT_NEAR(_force(atom4, 1), 2.0 * shortWay * std::cos(valueInRad), 1e-10);
}

/**
 * @brief the bias force is added to the forces of earlier calls
 */
TEST_F(TestHarmonicBias, evaluateAccumulatesTheForces)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );
    cv::HarmonicBias<Distance> bias(
        distanceCV,
        1.0 * angstrom,
        2.0 * kcal_per_mol / (angstrom * angstrom)
    );

    static_cast<void>(bias.evaluate(_simulationBox));
    const auto once = _force(atom1, 0);
    static_cast<void>(bias.evaluate(_simulationBox));

    EXPECT_NEAR(once, 2.0, 1e-12);
    EXPECT_NEAR(_force(atom1, 0), 2.0 * once, 1e-12);
}

/**
 * @brief the bias is used through the interface of the base class
 */
TEST_F(TestHarmonicBias, usableThroughTheBaseClass)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("distanceCV"),
        std::monostate{},
        {atom1, atom2}
    );
    std::unique_ptr<cv::Bias> bias =
        std::make_unique<cv::HarmonicBias<Distance>>(
            distanceCV,
            1.0 * angstrom,
            2.0 * kcal_per_mol / (angstrom * angstrom)
        );

    EXPECT_NEAR(
        bias->evaluate(_simulationBox).first.numerical_value_in(kcal_per_mol),
        1.0,
        1e-12
    );
}

/**
 * @brief the description gives the parameters as in the CV file, with their
 * units and without a loss of digits
 */
TEST_F(TestHarmonicBias, describe)
{
    auto *atom1 = _addAtom({0.0, 0.0, 0.0});
    auto *atom2 = _addAtom({2.0, 0.0, 0.0});
    auto *atom3 = _addAtom({0.0, 2.0, 0.0});

    cv::DistanceCV distanceCV(
        CVLabel("d_OO"),
        std::monostate{},
        {atom1, atom2}
    );
    const cv::HarmonicBias<Distance> distanceBias(
        distanceCV,
        3.5 * angstrom,
        0.0000125 * kcal_per_mol / (angstrom * angstrom)
    );
    EXPECT_EQ(
        distanceBias.describe(),
        "harmonic cv=d_OO target=3.5 Angstrom k=1.25e-05 kcal/mol/Angstrom^2"
    );

    cv::AngleCV angleCV(
        CVLabel("a_OHO"),
        std::monostate{},
        {atom1, atom2, atom3}
    );
    const cv::HarmonicBias<Angle> angleBias(
        angleCV,
        109.4712 * deg,
        5.0 * kcal_per_mol / (rad * rad)
    );
    EXPECT_EQ(
        angleBias.describe(),
        "harmonic cv=a_OHO target=109.4712 deg k=5 kcal/mol/rad^2"
    );
}
