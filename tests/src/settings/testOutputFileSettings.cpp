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

#include <cstdint>

#include "fileExtensions.hpp"
#include "fileInfo.hpp"
#include "outputFileSettings.hpp"

struct TestOutputFileSettings
{
    static std::string determineMostCommonPrefix(
        const OutputFileSettings& settings
    );

    static void replaceDefaultValues(
        OutputFileSettings& settings,
        const std::string&  prefix
    );
};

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
    OutputFileSettings settings;
    settings.set_outputFrequencyByUser(0);
    settings.finalize();
    EXPECT_EQ(settings.get_outputFrequency(), UINT64_MAX);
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

TEST(TestOutputSettings, setsHybridCenterFilename)
{
    OutputFileSettings settings;
    settings.setFileNameByUser("center.xyz", HybridCenterFile);
    EXPECT_EQ(settings.getFileName(HybridCenterFile), "center.xyz");
}

TEST(TestOutputSettings, replacesDefaultHybridCenterFilenameWithPrefix)
{
    OutputFileSettings settings;
    TestOutputFileSettings::replaceDefaultValues(settings, "centerPrefix");

    EXPECT_EQ(
        settings.getFileName(HybridCenterFile),
        "centerPrefix.center.xyz"
    );
}

TEST(TestOutputSettings, preservesUserSetHybridCenterFilenameEqualToDefault)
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

TEST(TestOutputSettings, extxyzFilenameFollowsPrefix)
{
    OutputFileSettings settings;
    settings.set_filePrefixByUser("run");
    settings.set_filePrefixByUser("run");
    settings.finalize();
    EXPECT_EQ(settings.getFileName(ExtXYZFile), "run.extxyz");
    EXPECT_EQ(settings.getFileName(H5MDFile), "run.h5md");
    EXPECT_EQ(settings.getFileName(ASEFile), "run.ase.traj");

    OutputFileSettings named;
    named.setFileNameByUser("water.extxyz", ExtXYZFile);
    named.setFileNameByUser("water.h5md", H5MDFile);
    named.setFileNameByUser("water.ase.traj", ASEFile);
    named.finalize();
    EXPECT_EQ(named.getFileName(ExtXYZFile), "water.extxyz");
    EXPECT_EQ(named.getFileName(H5MDFile), "water.h5md");
    EXPECT_EQ(named.getFileName(ASEFile), "water.ase.traj");
    EXPECT_EQ(named.getFileName(RestartFile), "water.rst");
}
