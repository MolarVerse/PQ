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
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "extxyzOutput.hpp"
#include "frame.hpp"
#include "physicalData.hpp"
#include "staticMatrix.hpp"
#include "testTrajectoryOutput.hpp"
#include "unitSettings.hpp"
#include "units/unitVariants.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "virialOutput.hpp"

namespace
{
    /**
     * @brief write one virial to extxyz and .vir and compare the 9 values
     *
     * @param simulationBox
     * @param unitSettings
     */
    void expectExtxyzVirialEqualsVirFile(
        const molsys::SimulationBox &simulationBox,
        const UnitSettings          &unitSettings
    )
    {
        const auto virial =
            linalg::tensor3D{
                linalg::Vec3D{1234.5678, -2.5e-3, 3.25},
                linalg::Vec3D{4.0e5, 5.5, -6.75},
                linalg::Vec3D{7.125, 8.0e-7, -9.875}
            } *
            kcal_per_mol;

        out::ExtxyzOutput extxyzOutput{"default.xyz", unitSettings};
        auto              frame = out::Frame{simulationBox};
        frame.virial            = virial;
        extxyzOutput.write(frame, 3);
        extxyzOutput.close();

        out::VirialOutput          virialOutput{"default.vir", unitSettings};
        physicalData::PhysicalData physicalData;
        physicalData.set_virial(virial);
        virialOutput.write(3, physicalData);
        virialOutput.close();

        std::ifstream extxyzFile("default.xyz");
        std::string   line;
        getline(extxyzFile, line);
        getline(extxyzFile, line);

        const std::string key   = R"(virial=")";
        const auto        start = line.find(key);
        ASSERT_NE(start, std::string::npos);
        std::istringstream extxyzValues{line.substr(start + key.size())};

        std::ifstream virFile("default.vir");
        std::size_t   step = 0;
        virFile >> step;
        EXPECT_EQ(step, 3U);

        for (std::size_t index = 0; index < 9; ++index)
        {
            double extxyzValue = 0.0;
            double virValue    = 0.0;
            extxyzValues >> extxyzValue;
            virFile >> virValue;

            EXPECT_NEAR(extxyzValue, virValue, 1e-5 * std::abs(virValue));
        }

        EXPECT_EQ(std::remove("default.vir"), 0);
    }
}   // namespace

/**
 * @brief one frame in PQ units with cell, step, energy and virial in
 * the comment
 *
 */
TEST_F(TestTrajectoryOutput, writeExtxyz)
{
    UnitSettings      unitSettings;
    out::ExtxyzOutput output{"default.xyz", unitSettings};

    auto frame            = out::Frame{*_simulationBox};
    frame.potentialEnergy = -1.5 * kcal_per_mol;
    frame.virial =
        linalg::tensor3D{
            linalg::Vec3D{1.0, 2.0, 3.0},
            linalg::Vec3D{4.0, 5.0, 6.0},
            linalg::Vec3D{7.0, 8.0, -9.0}
        } *
        kcal_per_mol;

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
        R"(7.00000000e+00 8.00000000e+00 -9.00000000e+00" units=pq)"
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
 * @brief box, position, velocity and force follow the configured units
 */
TEST_F(TestTrajectoryOutput, writeExtxyzWithUserUnits)
{
    _unitSettings.set_outputUnitsByUser(
        OutputUnits{
            .box             = UnitChoice<"nm", mstd::units::nm>{},
            .position        = UnitChoice<"nm", mstd::units::nm>{},
            .velocity        = ASEVelocityUnit{},
            .force           = ASEForceUnit{},
            .angle           = PQOutputAngleUnit{},
            .momentum        = PQMomentumUnit{},
            .angularMomentum = PQAngularMomentumUnit{},
            .virial          = PQVirialUnit{},
            .stress          = PQStressUnit{},
            .energy          = PQEnergyUnit{},
            .temperature     = PQTemperatureUnit{},
            .pressure        = PQPressureUnit{},
            .volume          = PQVolumeUnit{},
            .density         = PQDensityUnit{}
        }
    );

    out::ExtxyzOutput output{"default.xyz", _unitSettings};
    output.write(out::Frame{*_simulationBox}, 7);
    output.close();

    std::ifstream file("default.xyz");
    std::string   line;

    getline(file, line);
    getline(file, line);
    // 10 Angstrom box edge
    EXPECT_NE(
        line.find(R"(Lattice="1.00000000 0.00000000 0.00000000)"),
        std::string::npos
    );
    EXPECT_EQ(line.find("units=pq"), std::string::npos);
    EXPECT_TRUE(line.ends_with(
        R"( units=custom Lattice_units="nm" pos_units="nm" )"
        R"(vel_units="Angstrom fs-1" forces_units="eV Angstrom-1" )"
        R"(energy_units="kcal mol-1" virial_units="kcal mol-1")"
    ));

    getline(file, line);
    getline(file, line);   // O: 1 2 3 Angstrom, 3 4 5 Angstrom/s, 2 3 4 force
    std::istringstream stream{line};

    std::string name;
    stream >> name;
    EXPECT_EQ(name, "O");

    std::array<double, 10> values{};
    for (auto &value : values)
    {
        stream >> value;
    }

    constexpr double eVUnit = 0.04336410390059322;

    EXPECT_NEAR(values[0], 0.1, 1e-8);
    EXPECT_NEAR(values[1], 0.2, 1e-8);
    EXPECT_NEAR(values[2], 0.3, 1e-8);
    EXPECT_NEAR(values[3], 3.0e-15, 1e-20);
    EXPECT_NEAR(values[4], 4.0e-15, 1e-20);
    EXPECT_NEAR(values[5], 5.0e-15, 1e-20);
    EXPECT_NEAR(values[6], 2.0 * eVUnit, 1e-7);
    EXPECT_NEAR(values[7], 3.0 * eVUnit, 1e-7);
    EXPECT_NEAR(values[8], 4.0 * eVUnit, 1e-7);
}

/**
 * @brief user units equal to the PQ defaults keep units=pq
 */
TEST_F(TestTrajectoryOutput, writeExtxyzWithUserPQUnits)
{
    _unitSettings.set_outputUnitsByUser(PQUnitDefaults);

    out::ExtxyzOutput output{"default.xyz", _unitSettings};
    output.write(out::Frame{*_simulationBox}, 7);
    output.close();

    std::ifstream file("default.xyz");
    std::string   line;

    getline(file, line);
    getline(file, line);
    EXPECT_TRUE(line.ends_with(R"(" units=pq)"));
}

/**
 * @brief one quantity in eV is enough to drop units=pq
 */
TEST_F(TestTrajectoryOutput, writeExtxyzWithUserEnergyUnit)
{
    auto outputUnits   = PQUnitDefaults;
    outputUnits.energy = ASEEnergyUnit{};
    _unitSettings.set_outputUnitsByUser(outputUnits);

    out::ExtxyzOutput output{"default.xyz", _unitSettings};
    output.write(out::Frame{*_simulationBox}, 7);
    output.close();

    std::ifstream file("default.xyz");
    std::string   line;

    getline(file, line);
    getline(file, line);
    EXPECT_TRUE(line.ends_with(
        R"( units=custom Lattice_units="Angstrom" pos_units="Angstrom" )"
        R"(vel_units="Angstrom s-1" forces_units="kcal mol-1 Angstrom-1" )"
        R"(energy_units="eV" virial_units="kcal mol-1")"
    ));
}

/**
 * @brief the extxyz virial has the same values as the .vir file
 */
TEST_F(TestTrajectoryOutput, extxyzVirialEqualsVirFile)
{
    expectExtxyzVirialEqualsVirFile(*_simulationBox, _unitSettings);
}

/**
 * @brief also with output units set by the user
 */
TEST_F(TestTrajectoryOutput, extxyzVirialEqualsVirFileWithUserUnits)
{
    _unitSettings.set_outputUnitsByUser(
        OutputUnits{
            .box             = UnitChoice<"nm", mstd::units::nm>{},
            .position        = UnitChoice<"nm", mstd::units::nm>{},
            .velocity        = ASEVelocityUnit{},
            .force           = ASEForceUnit{},
            .angle           = PQOutputAngleUnit{},
            .momentum        = PQMomentumUnit{},
            .angularMomentum = PQAngularMomentumUnit{},
            .virial          = PQVirialUnit{},
            .stress          = PQStressUnit{},
            .energy          = PQEnergyUnit{},
            .temperature     = PQTemperatureUnit{},
            .pressure        = PQPressureUnit{},
            .volume          = PQVolumeUnit{},
            .density         = PQDensityUnit{}
        }
    );

    expectExtxyzVirialEqualsVirFile(*_simulationBox, _unitSettings);
}
