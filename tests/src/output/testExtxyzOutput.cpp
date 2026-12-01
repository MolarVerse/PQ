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

#include <fstream>
#include <string>

#include "extxyzOutput.hpp"
#include "frame.hpp"
#include "staticMatrix.hpp"
#include "testTrajectoryOutput.hpp"
#include "units.hpp"
#include "vector3d.hpp"

/**
 * @brief one frame in PQ units with cell, step, energy, virial and stress in
 * the comment
 *
 */
TEST_F(TestTrajectoryOutput, writeExtxyz)
{
    out::ExtxyzOutput output{"default.xyz"};

    auto frame            = out::Frame{*_simulationBox};
    frame.potentialEnergy = -1.5 * kcal_per_mol;
    frame.virial =
        linalg::tensor3D{
            linalg::Vec3D{1.0, 2.0, 3.0},
            linalg::Vec3D{4.0, 5.0, 6.0},
            linalg::Vec3D{7.0, 8.0, -9.0}
        } *
        kcal_per_mol;
    frame.stress =
        linalg::tensor3D{
            linalg::Vec3D{0.1, 0.2, 0.3},
            linalg::Vec3D{0.4, 0.5, 0.6},
            linalg::Vec3D{0.7, 0.8, -0.9}
        } *
        kcal_per_mol / angstrom3;

    output.write(frame, 7);
    output.close();

    std::ifstream file("default.xyz");
    std::string   line;

    getline(file, line);
    EXPECT_EQ(line, "3");
    getline(file, line);
    EXPECT_EQ(
        line,
        R"(Lattice="10.00000000 0.00000000 0.00000000 0.00000000 10.00000000 0.00000000 0.00000000 0.00000000 10.00000000" Properties=species:S:1:pos:R:3:vel:R:3:forces:R:3:charge:R:1 pbc="T T T" step=7 energy=-1.5000000000 )"
        R"(virial="1.00000000e+00 2.00000000e+00 3.00000000e+00 )"
        R"(4.00000000e+00 5.00000000e+00 6.00000000e+00 )"
        R"(7.00000000e+00 8.00000000e+00 -9.00000000e+00" )"
        R"(stress="1.00000000e-01 2.00000000e-01 3.00000000e-01 )"
        R"(4.00000000e-01 5.00000000e-01 6.00000000e-01 )"
        R"(7.00000000e-01 8.00000000e-01 -9.00000000e-01" units=pq)"
    );
    getline(file, line);
    EXPECT_EQ(
        line,
        "H          1.00000000      1.00000000      1.00000000       "
        "1.00000000e+00       1.00000000e+00       1.00000000e+00      "
        "1.00000000      1.00000000      1.00000000      1.00000000"
    );
    getline(file, line);
    EXPECT_EQ(
        line,
        "O          1.00000000      2.00000000      3.00000000       "
        "3.00000000e+00       4.00000000e+00       5.00000000e+00      "
        "2.00000000      3.00000000      4.00000000     -1.00000000"
    );
    getline(file, line);
    EXPECT_EQ(
        line,
        "Ar         1.00000000      1.00000000      1.00000000       "
        "1.00000000e+00       1.00000000e+00       1.00000000e+00      "
        "1.00000000      1.00000000      1.00000000      0.00000000"
    );
    EXPECT_FALSE(getline(file, line));
}

/**
 * @brief MM forces give no stress tensor, so the comment has no stress key
 *
 */
TEST_F(TestTrajectoryOutput, writeExtxyzWithoutStress)
{
    out::ExtxyzOutput output{"default.xyz"};

    auto frame   = out::Frame{*_simulationBox};
    frame.virial = linalg::tensor3D{2.0} * kcal_per_mol;

    output.write(frame, 1);
    output.close();

    std::ifstream file("default.xyz");
    std::string   line;

    getline(file, line);
    getline(file, line);
    EXPECT_TRUE(line.ends_with(
        R"(energy=0.0000000000 )"
        R"(virial="2.00000000e+00 2.00000000e+00 2.00000000e+00 )"
        R"(2.00000000e+00 2.00000000e+00 2.00000000e+00 )"
        R"(2.00000000e+00 2.00000000e+00 2.00000000e+00" units=pq)"
    ));
    EXPECT_EQ(line.find("stress="), std::string::npos);
}
