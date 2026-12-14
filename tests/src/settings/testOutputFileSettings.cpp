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
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

#include "enums/jobType.hpp"
#include "exceptions.hpp"
#include "fileExtensions.hpp"
#include "fileInfo.hpp"
#include "outputFileSettings.hpp"
#include "settings.hpp"
#include "throwWithMessage.hpp"

struct TestOutputFileSettings
{
    static std::string determineMostCommonPrefix(
        const OutputFileSettings& settings
    );

    static void replaceDefaultValues(
        OutputFileSettings& settings,
        const std::string&  prefix
    );

    static std::vector<FileInfo> getRequiredFiles(
        const OutputFileSettings& settings,
        const GeneralSettings&    generalSettings,
        bool                      optimizeBeforeHessian
    );
};

std::vector<FileInfo> TestOutputFileSettings::getRequiredFiles(
    const OutputFileSettings& settings,
    const GeneralSettings&    generalSettings,
    bool                      optimizeBeforeHessian
)
{
    return settings._getRequiredFiles(generalSettings, optimizeBeforeHessian);
}

std::string TestOutputFileSettings::determineMostCommonPrefix(
    const OutputFileSettings& settings
)
{
    return settings._determineMostCommonPrefix();
}

void TestOutputFileSettings::replaceDefaultValues(
    OutputFileSettings& settings,
    const std::string&  prefix
)
{
    settings._replaceDefaultValues(prefix);
}

/**
 * @brief tests setting output frequency
 *
 */
TEST(TestOutputSettings, setSpecialOutputFrequency)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.set_outputFrequencyByUser(0);
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.finalize(settings.generalSettings, true);
    EXPECT_EQ(settings.outputFiles.get_outputFrequency(), UINT64_MAX);
}

/**
 * @brief tests that output metadata is opt-in
 *
 */
TEST(TestOutputSettings, includeOutputMetadataDefaultsToFalse)
{
    OutputFileSettings settings;
    EXPECT_FALSE(settings.get_includeOutputMetadata());
    EXPECT_FALSE(settings.get_includeOutputMetadata());

    settings.set_includeOutputMetadataByUser(true);
    EXPECT_TRUE(settings.get_includeOutputMetadata());
    settings.set_includeOutputMetadataByUser(true);
    EXPECT_TRUE(settings.get_includeOutputMetadata());

    settings.set_includeOutputMetadataByUser(false);
    settings.set_includeOutputMetadataByUser(false);
}

TEST(TestOutputSettings, determinesMostCommonConfiguredPrefix)
{
    OutputFileSettings settings;
    settings.setFileNameByUser("production.rst", RestartFile);
    settings.setFileNameByUser("production.en", EnergyFile);
    settings.setFileNameByUser("production.xyz", PositionFile);
    settings.setFileNameByUser("optimization.opt", OptimizationFile);
    settings.set_filePrefixByUser("production");
    settings.set_overwriteOutputFilesByUser(true);
    settings.set_outputFrequencyByUser(5);

    EXPECT_EQ(
        TestOutputFileSettings::determineMostCommonPrefix(settings),
        "production"
    );
    EXPECT_EQ(settings.getFileName(OptimizationFile), "optimization.opt");
    EXPECT_EQ(settings.get_filePrefix(), "production");
    EXPECT_TRUE(settings.get_overwriteOutputFiles());
    EXPECT_EQ(settings.get_outputFrequency(), 5);
}

TEST(TestOutputSettings, setsHybridCenterFileName)
{
    OutputFileSettings settings;
    settings.setFileNameByUser("center.xyz", HybridCenterFile);
    EXPECT_EQ(settings.getFileName(HybridCenterFile), "center.xyz");
}

TEST(TestOutputSettings, replacesDefaultHybridCenterFileNameWithPrefix)
{
    OutputFileSettings settings;
    TestOutputFileSettings::replaceDefaultValues(settings, "centerPrefix");

    EXPECT_EQ(
        settings.getFileName(HybridCenterFile),
        "centerPrefix.center.xyz"
    );
}

TEST(TestOutputSettings, preservesUserSetHybridCenterFileNameEqualToDefault)
{
    OutputFileSettings settings;
    settings.setFileNameByUser(
        DefaultFiles::getDefaultFileName(HybridCenterFile),
        HybridCenterFile
    );
    TestOutputFileSettings::replaceDefaultValues(settings, "centerPrefix");

    EXPECT_EQ(
        settings.getFileName(HybridCenterFile),
        DefaultFiles::getDefaultFileName(HybridCenterFile)
    );
}

TEST(TestOutputSettings, trajectoryFormatDefaultsToXyz)
{
    OutputFileSettings settings;
    EXPECT_EQ(settings.get_trajFormat(), TrajectoryFormat::XYZ);
    EXPECT_EQ(settings.get_trajFormat(), TrajectoryFormat::XYZ);

    settings.set_trajFormatByUser(TrajectoryFormat::EXTXYZ);
    EXPECT_EQ(settings.get_trajFormat(), TrajectoryFormat::EXTXYZ);
    settings.set_trajFormatByUser(TrajectoryFormat::EXTXYZ);
    EXPECT_EQ(settings.get_trajFormat(), TrajectoryFormat::EXTXYZ);
}

TEST(TestOutputSettings, extxyzFileNameFollowsPrefix)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.outputFiles.set_filePrefixByUser("run");
    settings.outputFiles.set_filePrefixByUser("run");
    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    settings.outputFiles.finalize(settings.generalSettings, true);
    EXPECT_EQ(settings.outputFiles.getFileName(ExtXYZFile), "run.extxyz");
    EXPECT_EQ(settings.outputFiles.getFileName(H5MDFile), "run.h5md");
    EXPECT_EQ(settings.outputFiles.getFileName(ASEFile), "run.ase.traj");
    EXPECT_EQ(settings.outputFiles.getFileName(ZarrFile), "run.traj.zarr");

    Settings settings2;
    settings2.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    auto& named = settings2.outputFiles;
    named.setFileNameByUser("water.extxyz", ExtXYZFile);
    named.setFileNameByUser("water.h5md", H5MDFile);
    named.setFileNameByUser("water.ase.traj", ASEFile);
    named.setFileNameByUser("water.traj.zarr", ZarrFile);
    named.set_overwriteOutputFilesByUser(true);
    named.finalize(settings2.generalSettings, true);
    EXPECT_EQ(named.getFileName(ExtXYZFile), "water.extxyz");
    EXPECT_EQ(named.getFileName(H5MDFile), "water.h5md");
    EXPECT_EQ(named.getFileName(ASEFile), "water.ase.traj");
    EXPECT_EQ(named.getFileName(ZarrFile), "water.traj.zarr");
    EXPECT_EQ(named.getFileName(RestartFile), "water.rst");
}

namespace
{
    bool contains(const std::vector<FileInfo>& files, const FileInfo& file)
    {
        return std::ranges::find(files, file) != files.end();
    }
}   // namespace

TEST(TestOutputSettings, requiredFilesOfMDWithPlainTrajectory)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    const auto files = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );

    for (const auto& file : std::vector<FileInfo>{
             LogFile,
             TimingsFile,
             RestartFile,
             EnergyFile,
             InfoFile,
             InstEnFile,
             MomentumFile,
             VirialFile,
             StressFile,
             BoxFile
         })
    {
        EXPECT_TRUE(contains(files, file));
    }

    for (const auto& file : {PositionFile, VelocityFile, ForceFile, ChargeFile})
    {
        EXPECT_TRUE(contains(files, file));
    }

    for (const auto& file : {ExtXYZFile, H5MDFile, ASEFile, ZarrFile})
    {
        EXPECT_FALSE(contains(files, file));
    }

    EXPECT_FALSE(contains(files, HybridCenterFile));
    EXPECT_FALSE(contains(files, RpmdRestartFile));
    EXPECT_FALSE(contains(files, OptimizationFile));
}

TEST(TestOutputSettings, requiredFilesOfMDWithOtherTrajectoryFormats)
{
    Settings settings;

    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::EXTXYZ);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    auto files = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(files, ExtXYZFile));
    EXPECT_FALSE(contains(files, PositionFile));
    EXPECT_FALSE(contains(files, VelocityFile));
    EXPECT_FALSE(contains(files, ForceFile));
    EXPECT_FALSE(contains(files, ChargeFile));

    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::H5MD);
    files = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(files, H5MDFile));
    EXPECT_FALSE(contains(files, ExtXYZFile));

    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ASE);
    files = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(files, ASEFile));
    EXPECT_FALSE(contains(files, H5MDFile));

    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::ZARR);
    files = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(files, ZarrFile));
    EXPECT_FALSE(contains(files, ASEFile));
    EXPECT_FALSE(contains(files, PositionFile));
}

TEST(TestOutputSettings, requiredFilesOfHybridAndRingPolymerJobs)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QMMM_MD);

    const auto hybrid = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(hybrid, HybridCenterFile));
    EXPECT_FALSE(contains(hybrid, RpmdRestartFile));

    settings.generalSettings.set_jobTypeByUser(JobType::RING_POLYMER_QM_MD);
    const auto rpmd = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );

    for (const auto& file : std::vector<FileInfo>{
             RpmdRestartFile,
             RpmdPositionFile,
             RpmdVelocityFile,
             RpmdForceFile,
             RpmdChargeFile,
             RpmdEnergyFile
         })
    {
        EXPECT_TRUE(contains(rpmd, file));
    }
}

TEST(TestOutputSettings, requiredFilesOfOptimizationAndHessianJobs)
{
    Settings settings;
    settings.outputFiles.set_trajFormatByUser(TrajectoryFormat::EXTXYZ);
    settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    // geometry optimizations write text trajectories whatever the format
    const auto opt = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(opt, OptimizationFile));
    EXPECT_TRUE(contains(opt, PositionFile));
    EXPECT_TRUE(contains(opt, ForceFile));
    EXPECT_FALSE(contains(opt, VelocityFile));
    EXPECT_FALSE(contains(opt, InstEnFile));

    settings.generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);
    const auto hessian = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        false
    );
    EXPECT_FALSE(contains(hessian, OptimizationFile));

    const auto hessianOpt = TestOutputFileSettings::getRequiredFiles(
        settings.outputFiles,
        settings.generalSettings,
        true
    );
    EXPECT_TRUE(contains(hessianOpt, OptimizationFile));
}

TEST(TestOutputSettings, finalizeThrowsIfRequiredFileExists)
{
    const std::string existing = "reqFilesTest.log";
    std::ofstream{existing}.close();

    Settings settings;
    settings.outputFiles.set_filePrefixByUser("reqFilesTest");
    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);

    EXPECT_THROW_MSG(
        settings.outputFiles.finalize(settings.generalSettings, true),
        exc::InputFileException,
        "File already exists - file name = " + existing
    );

    settings.outputFiles.set_overwriteOutputFilesByUser(true);
    EXPECT_NO_THROW(
        settings.outputFiles.finalize(settings.generalSettings, true)
    );

    std::filesystem::remove(existing);
}

TEST(TestOutputSettings, finalizeIgnoresExistingFilesOfOtherJobs)
{
    // the velocity file is not written by a geometry optimization
    const std::string existing = "reqFilesTest.vel";
    std::ofstream{existing}.close();

    Settings settings;
    settings.outputFiles.set_filePrefixByUser("reqFilesTest");
    settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    EXPECT_NO_THROW(
        settings.outputFiles.finalize(settings.generalSettings, true)
    );

    std::filesystem::remove(existing);
}
