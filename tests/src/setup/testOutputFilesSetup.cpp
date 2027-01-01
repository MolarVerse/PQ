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

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "h5mdOutput.hpp"
#include "logOutput.hpp"
#include "outputFileSettings.hpp"
#include "outputFilesSetup.hpp"
#include "setup.hpp"
#include "testSetup.hpp"
#include "throwWithMessage.hpp"
#include "timingsSettings.hpp"
#include "units/units.hpp"

namespace
{
    // every test wipes the on-disk files of the prefix first, so that
    // finalize() does not fail with "file already exists".
    constexpr const char *PREFIX = "ofsTest";

    void cleanupPrefix()
    {
        const std::vector<std::string> suffixes = {
            ".log",        ".info",       ".rst",        ".en",
            ".xyz",        ".center.xyz", ".timings",    ".force",
            ".instant_en", ".vel",        ".chrg",       ".mom",
            ".vir",        ".stress",     ".box",        ".rpmd.rst",
            ".rpmd.xyz",   ".rpmd.vel",   ".rpmd.force", ".rpmd.chrg",
            ".rpmd.en",    ".opt",        ".ref",        ".extxyz",
            ".h5md",       ".ase.traj",   ".traj.zarr"
        };

        for (const auto &suffix : suffixes)
        {
            static_cast<void>(
                std::filesystem::remove_all(std::string(PREFIX) + suffix)
            );
        }
    }
}   // namespace

TEST_F(TestSetup, setupOutputFilesOptJobUsesPrefixedFilesAndWritesLogHeader)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->timings.set_timeStepByUser(0.5 * fs);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    // the outputs get their final names when the engine is constructed
    engine::OptEngine optEngine(*_settings);

    // what driver::Driver::openLogFile does, the driver does not run here
    out::LogOutput::get().set_fileName(
        _settings->outputFiles.getFileName(LogFile)
    );
    out::LogOutput::get().writeHeader();

    EXPECT_NO_THROW(setup::setupOutputFiles(optEngine));
    out::LogOutput::get().close();

    EXPECT_EQ(
        out::LogOutput::get().get_fileName(),
        std::string(PREFIX) + ".log"
    );
    EXPECT_EQ(
        optEngine.getOptOutput().get_fileName(),
        std::string(PREFIX) + ".opt"
    );
    EXPECT_TRUE(std::filesystem::exists(std::string(PREFIX) + ".log"));

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesHybridPathAssignsCenterFile)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::QMMM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->timings.set_timeStepByUser(0.5 * fs);
    _settings->timings.set_numberOfStepsByUser(100U);

    _settings->finalize();
    engine::MMMDEngine      mdEngine(*_settings);
    setup::OutputFilesSetup setup(mdEngine);
    EXPECT_NO_THROW(setup.setup());

    EXPECT_EQ(
        mdEngine.getXyzHybridCenterOutput().get_fileName(),
        std::string(PREFIX) + ".center.xyz"
    );

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesMDPathPreservesLegacyEnergyFormatByDefault)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->timings.set_timeStepByUser(0.5 * fs);
    _settings->timings.set_numberOfStepsByUser(100U);

    _settings->finalize();
    engine::MMMDEngine      mdEngine(*_settings);
    setup::OutputFilesSetup setup(mdEngine);
    EXPECT_NO_THROW(setup.setup());

    // without metadata nothing is written, so the files are not created
    EXPECT_FALSE(std::filesystem::exists(std::string(PREFIX) + ".en"));
    EXPECT_FALSE(std::filesystem::exists(std::string(PREFIX) + ".instant_en"));

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesMDPathWritesEnabledMetadata)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->outputFiles.set_includeOutputMetadataByUser(true);
    _settings->timings.set_timeStepByUser(0.5 * fs);
    _settings->timings.set_numberOfStepsByUser(100U);

    _settings->finalize();
    engine::MMMDEngine      mdEngine(*_settings);
    setup::OutputFilesSetup setup(mdEngine);
    EXPECT_NO_THROW(setup.setup());

    mdEngine.getEnergyOutput().close();
    mdEngine.getInstantEnergyOutput().close();

    std::ifstream energyFile(std::string(PREFIX) + ".en");
    std::ifstream instantEnergyFile(std::string(PREFIX) + ".instant_en");
    std::string   line;

    std::getline(energyFile, line);   // marker
    std::getline(energyFile, line);
    EXPECT_EQ(line, "# timestep = 0.5 fs");
    std::getline(instantEnergyFile, line);   // marker
    std::getline(instantEnergyFile, line);
    EXPECT_EQ(line, "# timestep = 0.5 fs");

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesWritesNoMetadataWithoutOutput)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->outputFiles.set_includeOutputMetadataByUser(true);
    _settings->outputFiles.set_outputFrequencyByUser(0U);
    _settings->timings.set_numberOfStepsByUser(100U);

    _settings->finalize();
    engine::MMMDEngine      mdEngine(*_settings);
    setup::OutputFilesSetup setup(mdEngine);
    EXPECT_NO_THROW(setup.setup());

    mdEngine.getEnergyOutput().close();
    mdEngine.getInstantEnergyOutput().close();

    EXPECT_FALSE(std::filesystem::exists(std::string(PREFIX) + ".en"));
    EXPECT_FALSE(std::filesystem::exists(std::string(PREFIX) + ".instant_en"));

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesCreatesNoTrajectoryFilesBeforeTheFirstFrame)
{
    for (const auto format :
         {TrajectoryFormat::XYZ,
          TrajectoryFormat::EXTXYZ,
          TrajectoryFormat::H5MD,
          TrajectoryFormat::ASE,
          TrajectoryFormat::ZARR})
    {
        if (format == TrajectoryFormat::H5MD && !out::H5mdOutput::available())
        {
            continue;
        }

        cleanupPrefix();
        _settings = std::make_unique<Settings>();
        _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
        _settings->outputFiles.set_filePrefixByUser(PREFIX);
        _settings->outputFiles.set_trajFormatByUser(format);
        _settings->timings.set_numberOfStepsByUser(100U);

        _settings->finalize();
        engine::MMMDEngine      mdEngine(*_settings);
        setup::OutputFilesSetup setup(mdEngine);
        EXPECT_NO_THROW(setup.setup());

        const std::string prefix = PREFIX;

        for (const auto *suffix :
             {".xyz",
              ".vel",
              ".force",
              ".chrg",
              ".extxyz",
              ".h5md",
              ".ase.traj",
              ".traj.zarr"})
        {
            EXPECT_FALSE(std::filesystem::exists(prefix + suffix)) << suffix;
        }
    }

    cleanupPrefix();
}

TEST_F(TestSetup, h5mdTrajectoryNeedsHdf5)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->outputFiles.set_trajFormatByUser(TrajectoryFormat::H5MD);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    if (!out::H5mdOutput::available())
    {
        EXPECT_THROW_MSG(
            engine::MMMDEngine{*_settings},
            exc::CompileTimeException,
            "traj_format = h5md needs PQ built with -DBUILD_WITH_HDF5=ON"
        );
        cleanupPrefix();
        return;
    }

    {
        engine::MMMDEngine mdEngine(*_settings);
        EXPECT_FALSE(std::filesystem::exists(std::string(PREFIX) + ".h5md"));
    }

    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesMDPathZarrReplacesTrajectoryFiles)
{
    cleanupPrefix();
    const std::string store = std::string(PREFIX) + ".traj.zarr";
    std::filesystem::remove_all(store);

    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->outputFiles.set_trajFormatByUser(TrajectoryFormat::ZARR);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    {
        engine::MMMDEngine      mdEngine(*_settings);
        setup::OutputFilesSetup setup(mdEngine);
        EXPECT_NO_THROW(setup.setup());

        EXPECT_FALSE(std::filesystem::exists(store));

        const std::string prefix = PREFIX;
        for (const auto *suffix : {".xyz", ".vel", ".force", ".chrg"})
        {
            EXPECT_FALSE(std::filesystem::exists(prefix + suffix)) << suffix;
        }
    }

    std::filesystem::remove_all(store);
    cleanupPrefix();
}

TEST_F(TestSetup, setupOutputFilesRPMDPathRunsWithoutThrowing)
{
    cleanupPrefix();
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings->outputFiles.set_filePrefixByUser(PREFIX);
    _settings->timings.set_numberOfStepsByUser(100U);

    _settings->finalize();
    engine::MMMDEngine      mdEngine(*_settings);
    setup::OutputFilesSetup setup(mdEngine);
    EXPECT_NO_THROW(setup.setup());

    cleanupPrefix();
}

/**
 * @brief tests that the engine setup info writes the job type to the log file
 *
 */
TEST_F(TestSetup, writeEngineSetupInfo)
{
    auto &logOutput = out::LogOutput::get();

    setup::writeEngineSetupInfo(JobType::MM_MD);
    logOutput.close();

    const auto    fileName = logOutput.get_fileName();
    std::ifstream file(fileName);
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "INFO:    Setup of Engine for jobType: MM_MD");

    file.close();
    ASSERT_TRUE(std::remove(fileName.c_str()) == 0);
}
