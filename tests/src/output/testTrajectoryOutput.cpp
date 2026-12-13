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

#include "testTrajectoryOutput.hpp"

#include <iosfwd>
#include <string>

#include "frame.hpp"
#include "hybridConfigurator.hpp"
#include "hybridSettings.hpp"

/**
 * @brief Test the writeXyz method
 *
 */
TEST_F(TestTrajectoryOutput, writeXyz)
{
    _trajectoryOutput->writeXyz(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();
    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "3  10 10 10  90 90 90");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "H    \t     1.00000000\t     1.00000000\t     1.00000000");
    getline(file, line);
    EXPECT_EQ(line, "O    \t     1.00000000\t     2.00000000\t     3.00000000");
    getline(file, line);
    EXPECT_EQ(line, "Ar   \t     1.00000000\t     1.00000000\t     1.00000000");
}

/**
 * @brief box, angles and positions follow the configured units
 *
 */
TEST_F(TestTrajectoryOutput, writeXyzWithUserUnits)
{
    _unitSettings.set_outputUnitsByUser(
        OutputUnits{
            .box      = UnitChoice<"nm", mstd::units::nm>{},
            .position = UnitChoice<"nm", mstd::units::nm>{},
            .velocity = UnitChoice<
                "Angstrom s-1",
                mstd::units::angstrom / mstd::units::s>{},
            .force = UnitChoice<
                "kcal mol-1 Angstrom-1",
                mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>{},
            .angle    = UnitChoice<"rad", mstd::units::rad>{},
            .momentum = UnitChoice<
                "g mol-1 Angstrom fs-1",
                mstd::units::g / mstd::units::mol * mstd::units::angstrom /
                    mstd::units::fs>{},
            .angularMomentum = UnitChoice<
                "g mol-1 Angstrom2 fs-1",
                mstd::units::g / mstd::units::mol * mstd::units::angstrom *
                    mstd::units::angstrom / mstd::units::fs>{}
        }
    );

    _trajectoryOutput->writeXyz(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();

    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(
        line,
        "3  1 1 1  1.5707963267948966 1.5707963267948966 1.5707963267948966"
    );
    getline(file, line);
    getline(file, line);
    EXPECT_EQ(line, "H    \t     0.10000000\t     0.10000000\t     0.10000000");
    getline(file, line);
    EXPECT_EQ(line, "O    \t     0.10000000\t     0.20000000\t     0.30000000");
}

/**
 * @brief The box in the header is written exactly, not with 6 digits
 *
 */
TEST_F(TestTrajectoryOutput, writeHeaderBoxIsExact)
{
    molsys::OrthorhombicBox orthoBox{
        {27.44205774 * angstrom, 27.44205774 * angstrom, 27.44205774 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);

    _trajectoryOutput->writeXyz(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();
    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);

    EXPECT_EQ(line, "3  27.44205774 27.44205774 27.44205774  90 90 90");
}

/**
 * @brief Test optional step metadata in the xyz comment line
 *
 */
TEST_F(TestTrajectoryOutput, writeXyzMetadata)
{
    _trajectoryOutput->writeXyz(out::Frame{*_simulationBox}, 42, true);
    _trajectoryOutput->close();

    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    getline(file, line);
    EXPECT_EQ(line, "# step = 42");
}

/**
 * @brief Test the writeHybridCenterXyz method
 *
 */
TEST_F(TestTrajectoryOutput, writeHybridCenterXyz)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};

    _simulationBox->get_atoms(GlobalAtomIndex{1}).set_mass(1.0 * g_per_mol);
    hybridSettings.set_innerRegionCenterByUser({GlobalAtomIndex{1}});
    hybridConfigurator.calculateInnerRegionCenter(*_simulationBox);

    _trajectoryOutput->writeHybridCenterXyz(hybridConfigurator, 7, false);
    _trajectoryOutput->close();

    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "1");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "X    \t     1.00000000\t     2.00000000\t     3.00000000");
}

/**
 * @brief Test optional step metadata in the hybrid center xyz comment line
 *
 */
TEST_F(TestTrajectoryOutput, writeHybridCenterXyzMetadata)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};

    _simulationBox->get_atoms(GlobalAtomIndex{1}).set_mass(1.0 * g_per_mol);
    hybridSettings.set_innerRegionCenterByUser({GlobalAtomIndex{1}});
    hybridConfigurator.calculateInnerRegionCenter(*_simulationBox);

    _trajectoryOutput->writeHybridCenterXyz(hybridConfigurator, 42, true);
    _trajectoryOutput->close();

    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    getline(file, line);
    EXPECT_EQ(line, "# step = 42");
}

/**
 * @brief Test the writeVelocities method
 *
 */
TEST_F(TestTrajectoryOutput, writeVelocities)
{
    _trajectoryOutput->writeVelocities(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();
    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "3  10 10 10  90 90 90");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(
        line,
        "H    \t      1.00000000e+00\t      1.00000000e+00\t      "
        "1.00000000e+00"
    );
    getline(file, line);
    EXPECT_EQ(
        line,
        "O    \t      3.00000000e+00\t      4.00000000e+00\t      "
        "5.00000000e+00"
    );
    getline(file, line);
    EXPECT_EQ(
        line,
        "Ar   \t      1.00000000e+00\t      1.00000000e+00\t      "
        "1.00000000e+00"
    );
}

/**
 * @brief Test the writeForces method
 *
 */
TEST_F(TestTrajectoryOutput, writeForces)
{
    _trajectoryOutput->writeForces(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();
    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "3  10 10 10  90 90 90");
    getline(file, line);
    EXPECT_EQ(line, "# Total force = 8.77496e+00 kcal/mol/Angstrom");
    getline(file, line);
    EXPECT_EQ(line, "H    \t     1.00000000\t     1.00000000\t     1.00000000");
    getline(file, line);
    EXPECT_EQ(line, "O    \t     2.00000000\t     3.00000000\t     4.00000000");
    getline(file, line);
    EXPECT_EQ(line, "Ar   \t     1.00000000\t     1.00000000\t     1.00000000");
}

/**
 * @brief Test optional step metadata in the force comment line
 *
 */
TEST_F(TestTrajectoryOutput, writeForcesMetadata)
{
    _trajectoryOutput->writeForces(out::Frame{*_simulationBox}, 42, true);
    _trajectoryOutput->close();

    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    getline(file, line);
    EXPECT_EQ(line, "# step = 42; Total force = 8.77496e+00 kcal/mol/Angstrom");
}

/**
 * @brief Test the writeXyz method
 *
 */
TEST_F(TestTrajectoryOutput, writeCharges)
{
    _trajectoryOutput->writeCharges(out::Frame{*_simulationBox}, 1, false);
    _trajectoryOutput->close();
    std::ifstream file("default.xyz");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "3  10 10 10  90 90 90");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "H    \t     1.00000000");
    getline(file, line);
    EXPECT_EQ(line, "O    \t    -1.00000000");
    getline(file, line);
    EXPECT_EQ(line, "Ar   \t     0.00000000");
}
