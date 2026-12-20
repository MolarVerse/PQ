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

#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvForceCheck.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/cvSettings.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/units.hpp"

/**
 * @class TestCVForces
 *
 * @brief the force of every collective variable is the negative gradient of
 * its value, checked by central differences on small irregular geometries
 */
class TestCVForces : public TestCV
{
   protected:
    std::vector<molsys::Atom *> _atoms;

    void _build(const std::vector<std::array<double, 3>> &positions);
};

void TestCVForces::_build(const std::vector<std::array<double, 3>> &positions)
{
    double massInGPerMol = 1.0;
    for (const auto &position : positions)
    {
        auto *atom = _addAtom(position);
        atom->set_mass(massInGPerMol * g_per_mol);
        massInGPerMol += 2.5;
        _atoms.push_back(atom);
    }
}

TEST_F(TestCVForces, distance)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.9}});

    cv::DistanceCV distanceCV(
        {_atoms[0], _atoms[1]},
        CVLabel("distance"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        distanceCV,
        _simulationBox,
        _atoms
    );
}

TEST_F(TestCVForces, distanceAcrossThePeriodicBoundary)
{
    _build({{0.4, 3.3, 4.2}, {9.1, 2.2, 5.9}});

    cv::DistanceCV distanceCV(
        {_atoms[0], _atoms[1]},
        CVLabel("distance"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        distanceCV,
        _simulationBox,
        _atoms
    );
}

TEST_F(TestCVForces, angle)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.1}, {4.9, 3.0, 4.4}});

    cv::AngleCV angleCV(
        {_atoms[0], _atoms[1], _atoms[2]},
        CVLabel("angle"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(angleCV, _simulationBox, _atoms);
}

TEST_F(TestCVForces, dihedral)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.1}, {4.9, 3.0, 4.4}, {5.6, 4.1, 5.3}}
    );

    cv::DihedralCV dihedralCV(
        {_atoms[0], _atoms[1], _atoms[2], _atoms[3]},
        CVLabel("dihedral"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        dihedralCV,
        _simulationBox,
        _atoms
    );
}

TEST_F(TestCVForces, gyrationRadiusMassWeighted)
{
    _build(
        {{2.1, 3.3, 4.2},
         {3.4, 2.2, 5.1},
         {4.9, 3.0, 4.4},
         {5.6, 4.1, 5.3},
         {3.0, 5.2, 3.1}}
    );

    cv::GyrationRadiusCV gyrationCV(
        _atoms,
        CVLabel("rg"),
        cv::GyrationRadiusSettings{.massWeighted = true}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        gyrationCV,
        _simulationBox,
        _atoms
    );
}

TEST_F(TestCVForces, gyrationRadiusGeometrical)
{
    _build(
        {{2.1, 3.3, 4.2},
         {3.4, 2.2, 5.1},
         {4.9, 3.0, 4.4},
         {5.6, 4.1, 5.3},
         {3.0, 5.2, 3.1}}
    );

    cv::GyrationRadiusCV gyrationCV(
        _atoms,
        CVLabel("rg"),
        cv::GyrationRadiusSettings{.massWeighted = false}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        gyrationCV,
        _simulationBox,
        _atoms
    );
}

TEST_F(TestCVForces, gyrationRadiusAcrossThePeriodicBoundary)
{
    _build({{9.5, 3.3, 4.2}, {0.6, 2.2, 5.1}, {9.9, 3.9, 4.4}, {0.2, 4.1, 3.3}}
    );

    cv::GyrationRadiusCV gyrationCV(
        _atoms,
        CVLabel("rg"),
        cv::GyrationRadiusSettings{.massWeighted = true}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        gyrationCV,
        _simulationBox,
        _atoms
    );
}
