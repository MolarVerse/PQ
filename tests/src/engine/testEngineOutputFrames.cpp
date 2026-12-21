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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "atom.hpp"
#include "engineOutput.hpp"
#include "enums/rstMetaData.hpp"
#include "exceptions.hpp"
#include "frame.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "outputFileSettings.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "staticMatrix.hpp"
#include "thermostat.hpp"
#include "throwWithMessage.hpp"
#include "trajOutput.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "version.hpp"

namespace
{
    molsys::SimulationBox makeSimulationBox()
    {
        molsys::SimulationBox simulationBox;
        simulationBox.setBox(
            molsys::OrthorhombicBox{
                {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
            },
            false
        );

        molsys::Molecule molecule{MolType{1}};

        for (std::size_t i = 0; i < 2; ++i)
        {
            auto       atom = std::make_shared<molsys::Atom>();
            const auto x    = static_cast<double>(i) + 1.0;
            atom->set_name(i == 0 ? "O" : "H");
            atom->set_position(
                {x * angstrom, 2.0 * x * angstrom, 3.0 * x * angstrom}
            );
            atom->set_velocity(linalg::Vec3D{0.1 * x, 0.0, 0.0} * angstrom / s);
            atom->set_force(
                linalg::Vec3D{0.0, -x, 0.0} * kcal_per_mol / angstrom
            );
            molecule.add_atoms(atom);
            simulationBox.add_atoms(atom);
        }

        simulationBox.add_molecules(molecule);

        return simulationBox;
    }

    std::string readFile(const std::string &name)
    {
        std::ifstream      file(name);
        std::ostringstream content;
        content << file.rdbuf();
        return content.str();
    }

    // writes 3 frames with async output on or off, as xyz files or one
    // extxyz file; returns the files' content
    std::string writeFrames(bool async, bool extxyz)
    {
        const std::string prefix =
            std::string(async ? "engineOutputAsync" : "engineOutputSync") +
            (extxyz ? "Ext" : "");

        Settings settings;
        settings.outputFiles.set_asyncOutputByUser(async);
        settings.outputFiles.set_filePrefixByUser(prefix);
        settings.outputFiles.set_overwriteOutputFilesByUser(true);
        settings.outputFiles.set_trajFormatByUser(
            extxyz ? TrajectoryFormat::EXTXYZ : TrajectoryFormat::XYZ
        );
        settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
        settings.outputFiles.finalize(settings.generalSettings, true);

        std::string content;

        {
            engine::EngineOutput output{
                settings.outputFiles,
                settings.referenceSettings,
                settings.unitSettings
            };

            const auto                   simulationBox = makeSimulationBox();
            const thermostat::Thermostat thermostat{};

            for (std::size_t step = 1; step <= 3; ++step)
            {
                physicalData::PhysicalData physicalData;
                physicalData.set_qmEnergy(
                    -1.5 * static_cast<double>(step) * kcal_per_mol
                );
                physicalData.set_virial(
                    linalg::tensor3D{static_cast<double>(step)} * kcal_per_mol
                );

                output.writeFrame(
                    simulationBox,
                    thermostat,
                    step,
                    physicalData,
                    100 * fs
                );
            }

            output.waitForFrames();
        }

        for (const auto *suffix :
             {".xyz", ".vel", ".force", ".chrg", ".rst", ".extxyz"})
        {
            const auto name  = prefix + suffix;
            content         += std::string(suffix) + ":" + readFile(name);
            std::filesystem::remove(name);
        }

        return content;
    }
}   // namespace

TEST(TestEngineOutputFrames, asyncAndSyncWriteTheSameFiles)
{
    for (const bool extxyz : {false, true})
    {
        const auto sync = writeFrames(false, extxyz);

        EXPECT_FALSE(sync.empty());
        EXPECT_EQ(writeFrames(true, extxyz), sync);
    }
}

TEST(TestEngineOutputFrames, extxyzReplacesTheXyzFiles)
{
    const auto content = writeFrames(false, true);

    // the xyz, vel, force and chrg files are never created, so they read as
    // empty and are followed by the restart file, which starts with its
    // metadata line
    EXPECT_NE(
        content.find(
            std::string(".xyz:.vel:.force:.chrg:.rst:") +
            RestartFileMetaDataKeyWord + " " +
            RestartFileMetaDataMeta::toString(RestartFileMetaData::Version) +
            " " + CURRENT_VERSION.to_string() + "\nStep"
        ),
        std::string::npos
    );
    EXPECT_NE(content.find("energy=-4.5000000000 "), std::string::npos);
    EXPECT_NE(
        content.find(
            R"(virial="3.00000000e+00 3.00000000e+00 3.00000000e+00 )"
            R"(3.00000000e+00 3.00000000e+00 3.00000000e+00 )"
            R"(3.00000000e+00 3.00000000e+00 3.00000000e+00" units=pq)"
        ),
        std::string::npos
    );
}

TEST(TestEngineOutputFrames, aseTrajReplacesTheXyzFiles)
{
    const std::string prefix = "engineOutputAse";

    Settings settings;
    settings.outputFiles.set_asyncOutputByUser(false);
    settings.outputFiles.set_filePrefixByUser(prefix);
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ASE);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.finalize(settings.generalSettings, true);

    {
        engine::EngineOutput output{
            settings.outputFiles,
            settings.referenceSettings,
            settings.unitSettings
        };

        const auto                   simulationBox = makeSimulationBox();
        const thermostat::Thermostat thermostat{};

        physicalData::PhysicalData physicalData;
        physicalData.set_qmEnergy(-1.5 * kcal_per_mol);

        for (std::size_t step = 1; step <= 3; ++step)
        {
            output.writeFrame(
                simulationBox,
                thermostat,
                step,
                physicalData,
                100 * fs
            );
        }

        output.waitForFrames();
    }

    const auto   content = readFile(prefix + ".ase.traj");
    std::int64_t nItems  = 0;
    std::memcpy(&nItems, content.substr(32, 8).data(), sizeof(nItems));

    EXPECT_EQ(nItems, 3);
    EXPECT_NE(content.find(R"("info": {"step": 3}})"), std::string::npos);

    for (const auto *suffix : {".xyz", ".vel", ".force", ".chrg"})
    {
        EXPECT_FALSE(std::filesystem::exists(prefix + suffix)) << suffix;
    }

    std::filesystem::remove(prefix + ".ase.traj");
    std::filesystem::remove(prefix + ".rst");
}

TEST(TestEngineOutputFrames, zarrReplacesTheXyzFiles)
{
    const std::string prefix = "engineOutputZarr";
    const std::string store  = prefix + ".traj.zarr";

    Settings settings;
    settings.outputFiles.set_asyncOutputByUser(false);
    settings.outputFiles.set_filePrefixByUser(prefix);
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ZARR);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.finalize(settings.generalSettings, true);

    {
        engine::EngineOutput output{
            settings.outputFiles,
            settings.referenceSettings,
            settings.unitSettings
        };

        const auto                   simulationBox = makeSimulationBox();
        const thermostat::Thermostat thermostat{};

        physicalData::PhysicalData physicalData;
        physicalData.set_qmEnergy(-1.5 * kcal_per_mol);

        for (std::size_t step = 1; step <= 3; ++step)
        {
            output.writeFrame(
                simulationBox,
                thermostat,
                step,
                physicalData,
                100 * fs
            );
        }

        output.waitForFrames();
        output.getTrajOutput().close();
    }

    const auto metadata =
        readFile(store + "/particles/all/position/value/zarr.json");
    EXPECT_NE(metadata.find(R"("shape": [3, 2, 3])"), std::string::npos)
        << metadata;

    for (const auto *suffix : {".xyz", ".vel", ".force", ".chrg"})
    {
        EXPECT_FALSE(std::filesystem::exists(prefix + suffix)) << suffix;
    }

    std::filesystem::remove_all(store);
    std::filesystem::remove(prefix + ".rst");
}

TEST(TestEngineOutputFrames, zarrKeepsAllFramesWhenARunStops)
{
    const std::string prefix = "engineOutputZarrStop";
    const std::string store  = prefix + ".traj.zarr";

    Settings settings;
    settings.outputFiles.set_asyncOutputByUser(true);
    settings.outputFiles.set_filePrefixByUser(prefix);
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ZARR);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.finalize(settings.generalSettings, true);

    // like MDEngine::run on Ctrl-C: the error leaves the loop before
    // waitForFrames and close
    const auto stoppedRun = [&settings]
    {
        engine::EngineOutput output{
            settings.outputFiles,
            settings.referenceSettings,
            settings.unitSettings
        };

        const auto                       simulationBox = makeSimulationBox();
        const thermostat::Thermostat     thermostat{};
        const physicalData::PhysicalData physicalData;

        for (std::size_t step = 1; step <= 5; ++step)
        {
            output.writeFrame(
                simulationBox,
                thermostat,
                step,
                physicalData,
                100 * fs
            );
        }

        throw std::runtime_error("KeyboardInterrupt");
    };

    EXPECT_THROW_MSG(stoppedRun(), std::runtime_error, "KeyboardInterrupt");

    const auto metadata =
        readFile(store + "/particles/all/position/value/zarr.json");
    EXPECT_NE(metadata.find(R"("shape": [5, 2, 3])"), std::string::npos)
        << metadata;

    std::filesystem::remove_all(store);
    std::filesystem::remove(prefix + ".rst");
}

TEST(TestEngineOutputFrames, zarrNeedsTheFrameTime)
{
    const std::string prefix = "engineOutputZarrNoTime";

    Settings settings;
    settings.outputFiles.set_filePrefixByUser(prefix);
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ZARR);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.finalize(settings.generalSettings, true);

    {
        out::TrajOutput trajOutput{settings.outputFiles, settings.unitSettings};
        const out::Frame frame{makeSimulationBox()};

        EXPECT_THROW_MSG(
            trajOutput.writeFrame(frame, 1, false, std::nullopt),
            exc::InternalException,
            exc::InternalException(
                "Final time must be provided for Zarr output"
            )
                .what()
        );
    }

    std::filesystem::remove_all(prefix + ".traj.zarr");
}

TEST(TestEngineOutputFrames, asyncOutputFitsInHalfOfTheMemory)
{
    constexpr std::size_t nAtoms = 1'000'000;
    constexpr std::size_t GiB    = std::size_t{1} << 30U;

    EXPECT_TRUE(engine::EngineOutput::asyncOutputFits(nAtoms, std::nullopt));
    EXPECT_TRUE(engine::EngineOutput::asyncOutputFits(nAtoms, 64 * GiB));
    EXPECT_FALSE(engine::EngineOutput::asyncOutputFits(nAtoms, GiB / 4));
}
