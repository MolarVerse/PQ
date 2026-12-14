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

#include <string>
#include <vector>

#include "exceptions.hpp"
#include "fileInfo.hpp"
#include "outputFileSettings.hpp"
#include "outputInputParser.hpp"
#include "testInputFileReader.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief tests parsing the "outputfreq" command
 *
 * @details if the outputfreq is negative it throws inputFileException
 *
 */
TEST_F(TestInputFileReader, testParseOutputFreq)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("output_freq"));
    const auto &parseFunc = funcMap.at("output_freq");

    std::vector<std::string> lineElements = {"output_freq", "=", "1000"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.get_outputFrequency(), 1000);
    EXPECT_EQ(outputFileSettings.get_outputFrequency(), 1000);

    _clearParser(parser);

    lineElements = {"output_freq", "=", "-1000"};
    EXPECT_THROW_MSG(
        parseFunc(lineElements, 0),
        exc::InputFileException,
        "Invalid value \"-1000\" for key \"output_freq\" at line 0 in input "
        "file. Value must be a positive integer"
    );
}

/**
 * @brief tests parsing the "file_prefix" command
 *
 */
TEST_F(TestInputFileReader, testParseFilePrefix)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("file_prefix"));
    const auto &parseFunc = funcMap.at("file_prefix");

    const std::vector<std::string> lineElements = {
        "file_prefix",
        "=",
        "prefix"
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.get_filePrefix(), "prefix");
    EXPECT_EQ(outputFileSettings.get_filePrefix(), "prefix");
}

/**
 * @brief tests parsing the "output_file" command
 *
 */
TEST_F(TestInputFileReader, testParseLogFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("output_file"));
    const auto &parseFunc = funcMap.at("output_file");

    _fileName                             = "log.txt";
    std::vector<std::string> lineElements = {"output_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(LogFile), _fileName);
}

/**
 * @brief tests parsing the "info_file" command
 *
 */
TEST_F(TestInputFileReader, testParseInfoFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("info_file"));
    const auto &parseFunc = funcMap.at("info_file");

    _fileName                             = "info.txt";
    std::vector<std::string> lineElements = {"info_file", "=", "info.txt"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(InfoFile), "info.txt");
}

/**
 * @brief tests parsing the "energy_file" command
 *
 */
TEST_F(TestInputFileReader, testParseEnergyFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("energy_file"));
    const auto &parseFunc = funcMap.at("energy_file");

    _fileName                             = "energy.txt";
    std::vector<std::string> lineElements = {"energy_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(EnergyFile), _fileName);
}

/**
 * @brief tests parsing the "instant_energy_file" command
 *
 */
TEST_F(TestInputFileReader, testParseInstantEnergyFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("instant_energy_file"));
    const auto &parseFunc = funcMap.at("instant_energy_file");

    _fileName                                   = "instant_energy.txt";
    const std::vector<std::string> lineElements = {
        "instant_energy_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(InstEnFile), _fileName);
}

/**
 * @brief tests parsing the "traj_file" command
 *
 */
TEST_F(TestInputFileReader, testParseTrajectoryFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("traj_file"));
    const auto &parseFunc = funcMap.at("traj_file");

    _fileName                             = "trajectory.xyz";
    std::vector<std::string> lineElements = {"traj_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(PositionFile), _fileName);
}

/**
 * @brief tests parsing the "hybrid_center_file" command
 *
 */
TEST_F(TestInputFileReader, testParseHybridCenterFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("hybrid_center_file"));
    const auto &parseFunc = funcMap.at("hybrid_center_file");

    _fileName                                   = "center.xyz";
    const std::vector<std::string> lineElements = {
        "hybrid_center_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(HybridCenterFile), _fileName);
}

/**
 * @brief tests parsing the "velocity_file" command
 *
 */
TEST_F(TestInputFileReader, testVelocityFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("vel_file"));
    const auto &parseFunc = funcMap.at("vel_file");

    _fileName                             = "velocity.xyz";
    std::vector<std::string> lineElements = {"vel_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(VelocityFile), _fileName);
}

/**
 * @brief tests parsing the "force_file" command
 *
 */
TEST_F(TestInputFileReader, testForceFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("force_file"));
    const auto &parseFunc = funcMap.at("force_file");

    _fileName                             = "force.xyz";
    std::vector<std::string> lineElements = {"force_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ForceFile), _fileName);
}

/**
 * @brief tests parsing the "restart_file" command
 *
 */
TEST_F(TestInputFileReader, testParseRestartFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("restart_file"));
    const auto &parseFunc = funcMap.at("restart_file");

    _fileName                             = "restart.xyz";
    std::vector<std::string> lineElements = {"restart_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RestartFile), _fileName);
}

/**
 * @brief tests parsing the "charge_file" command
 *
 */
TEST_F(TestInputFileReader, testChargeFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("charge_file"));
    const auto &parseFunc = funcMap.at("charge_file");

    _fileName                             = "charge.xyz";
    std::vector<std::string> lineElements = {"charge_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ChargeFile), _fileName);
}

/**
 * @brief tests parsing the "extxyz_file" command
 *
 */
TEST_F(TestInputFileReader, testExtxyzFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("extxyz_file"));

    const auto &parseFunc = funcMap.at("extxyz_file");

    _fileName                             = "traj.extxyz";
    std::vector<std::string> lineElements = {"extxyz_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ExtXYZFile), _fileName);
}

/**
 * @brief tests parsing the "h5md_file" command
 *
 */
TEST_F(TestInputFileReader, testH5mdFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("h5md_file"));

    const auto &parseFunc = funcMap.at("h5md_file");

    _fileName                             = "traj.h5md";
    std::vector<std::string> lineElements = {"h5md_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(H5MDFile), _fileName);
}

/**
 * @brief tests parsing the "ase_traj_file" command
 *
 */
TEST_F(TestInputFileReader, testAseTrajFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("ase_traj_file"));

    const auto &parseFunc = funcMap.at("ase_traj_file");

    _fileName                             = "traj.ase.traj";
    std::vector<std::string> lineElements = {"ase_traj_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ASEFile), _fileName);
}

/**
 * @brief tests parsing the "zarr_traj_file" command
 *
 */
TEST_F(TestInputFileReader, testZarrTrajFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("zarr_traj_file"));

    const auto &parseFunc = funcMap.at("zarr_traj_file");

    _fileName                             = "traj.traj.zarr";
    std::vector<std::string> lineElements = {"zarr_traj_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ZarrFile), _fileName);
}

/**
 * @brief tests parsing the "traj_format" command
 *
 */
TEST_F(TestInputFileReader, testTrajectoryFormat)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("traj_format"));

    const auto &parseFunc = funcMap.at("traj_format");

    std::vector<std::string> lineElements = {"traj_format", "=", "extxyz"};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.get_trajFormat(), TrajectoryFormat::EXTXYZ);
    EXPECT_EQ(outputFileSettings.get_trajFormat(), TrajectoryFormat::EXTXYZ);

    OutputFileSettings       h5mdSettings;
    input::OutputInputParser h5mdParser(h5mdSettings);
    lineElements = {"traj_format", "=", "h5md"};
    keywordFuncs(h5mdParser).at("traj_format")(lineElements, 0);
    EXPECT_EQ(h5mdSettings.get_trajFormat(), TrajectoryFormat::H5MD);
    EXPECT_EQ(h5mdSettings.get_trajFormat(), TrajectoryFormat::H5MD);

    OutputFileSettings       aseSettings;
    input::OutputInputParser aseParser(aseSettings);
    lineElements = {"traj_format", "=", "ase"};
    keywordFuncs(aseParser).at("traj_format")(lineElements, 0);
    EXPECT_EQ(aseSettings.get_trajFormat(), TrajectoryFormat::ASE);
    EXPECT_EQ(aseSettings.get_trajFormat(), TrajectoryFormat::ASE);

    OutputFileSettings       zarrSettings;
    input::OutputInputParser zarrParser(zarrSettings);
    lineElements = {"traj_format", "=", "zarr"};
    keywordFuncs(zarrParser).at("traj_format")(lineElements, 0);
    EXPECT_EQ(zarrSettings.get_trajFormat(), TrajectoryFormat::ZARR);
}

/**
 * @brief tests parsing the "momentum_file" command
 *
 */
TEST_F(TestInputFileReader, testMomentumFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("momentum_file"));
    const auto &parseFunc = funcMap.at("momentum_file");

    _fileName                                   = "momentum.xyz";
    const std::vector<std::string> lineElements = {
        "momentum_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(MomentumFile), _fileName);
}

/**
 * @brief tests parsing the "virial_file" command
 *
 */
TEST_F(TestInputFileReader, testVirialFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("virial_file"));
    const auto &parseFunc = funcMap.at("virial_file");

    _fileName                                   = "viri.xyz";
    const std::vector<std::string> lineElements = {
        "virial_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(VirialFile), _fileName);
}

/**
 * @brief tests parsing the "stress_file" command
 *
 */
TEST_F(TestInputFileReader, testStressFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("stress_file"));
    const auto &parseFunc = funcMap.at("stress_file");

    _fileName                                   = "stress.xyz";
    const std::vector<std::string> lineElements = {
        "stress_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(StressFile), _fileName);
}

/**
 * @brief tests parsing the "box_file" command
 *
 */
TEST_F(TestInputFileReader, testBoxFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("box_file"));
    const auto &parseFunc = funcMap.at("box_file");

    _fileName                                   = "box.xyz";
    const std::vector<std::string> lineElements = {"box_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(BoxFile), _fileName);
}

/**
 * @brief tests parsing the "timings_file" command
 *
 */
TEST_F(TestInputFileReader, testTimingsFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("timings_file"));
    const auto &parseFunc = funcMap.at("timings_file");

    _fileName                                   = "timings.txt";
    const std::vector<std::string> lineElements = {
        "timings_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(TimingsFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_traj_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDTrajectoryFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_traj_file"));
    const auto &parseFunc = funcMap.at("rpmd_traj_file");

    _fileName                                   = "rpmd_traj.xyz";
    const std::vector<std::string> lineElements = {
        "rpmd_traj_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdPositionFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_restart_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDRestartFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_restart_file"));
    const auto &parseFunc = funcMap.at("rpmd_restart_file");

    _fileName                                   = "rpmd_traj.xyz";
    const std::vector<std::string> lineElements = {
        "rpmd_restart_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdRestartFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_energy_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDEnergyFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_energy_file"));
    const auto &parseFunc = funcMap.at("rpmd_energy_file");

    _fileName                                   = "rpmd_energy.txt";
    const std::vector<std::string> lineElements = {
        "rpmd_energy_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdEnergyFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_force_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDForceFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_force_file"));
    const auto &parseFunc = funcMap.at("rpmd_force_file");

    _fileName                                   = "rpmd_force.xyz";
    const std::vector<std::string> lineElements = {
        "rpmd_force_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdForceFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_charge_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDChargeFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_charge_file"));
    const auto &parseFunc = funcMap.at("rpmd_charge_file");

    _fileName                                   = "rpmd_charge.xyz";
    const std::vector<std::string> lineElements = {
        "rpmd_charge_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdChargeFile), _fileName);
}

/**
 * @brief tests parsing the "rpmd_velocity_file" command
 *
 */
TEST_F(TestInputFileReader, testRPMDVelocityFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("rpmd_vel_file"));
    const auto &parseFunc = funcMap.at("rpmd_vel_file");

    _fileName                                   = "rpmd_velocity.xyz";
    const std::vector<std::string> lineElements = {
        "rpmd_vel_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(RpmdVelocityFile), _fileName);
}

/**
 * @brief tests parsing the "overwrite_output" command
 *
 */
TEST_F(TestInputFileReader, parseOverwriteOutput)
{
    OutputFileSettings outputFileSettings;
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("overwrite_output"));
    const auto &parseFunc = funcMap.at("overwrite_output");

    parseFunc({"overwrite_output", "=", "true"}, 0);
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    parseFunc({"overwrite_output", "=", "yes"}, 0);
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    parseFunc({"overwrite_output", "=", "on"}, 0);
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_TRUE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    parseFunc({"overwrite_output", "=", "false"}, 0);
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    parseFunc({"overwrite_output", "=", "no"}, 0);
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    parseFunc({"overwrite_output", "=", "off"}, 0);
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());
    EXPECT_FALSE(outputFileSettings.get_overwriteOutputFiles());

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseFunc({"overwrite_output", "=", "notABool"}, 0),
        exc::InputFileException,
        "Invalid value \"notABool\" for key \"overwrite_output\" at line 0 in "
        "input file. Allowed values: on|off|true|false|yes|no"
    )
}

/**
 * @brief tests parsing the "include_output_metadata" command
 *
 */
TEST_F(TestInputFileReader, parseIncludeOutputMetadata)
{
    OutputFileSettings outputFileSettings;
    EXPECT_FALSE(outputFileSettings.get_includeOutputMetadata());
    EXPECT_FALSE(outputFileSettings.get_includeOutputMetadata());
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("include_output_metadata"));
    const auto &parseFunc = funcMap.at("include_output_metadata");

    parseFunc({"include_output_metadata", "=", "true"}, 0);
    EXPECT_TRUE(outputFileSettings.get_includeOutputMetadata());
    EXPECT_TRUE(outputFileSettings.get_includeOutputMetadata());

    _clearParser(parser);

    parseFunc({"include_output_metadata", "=", "false"}, 0);
    EXPECT_FALSE(outputFileSettings.get_includeOutputMetadata());
    EXPECT_FALSE(outputFileSettings.get_includeOutputMetadata());

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseFunc({"include_output_metadata", "=", "notABool"}, 0),
        exc::InputFileException,
        "Invalid value \"notABool\" for key \"include_output_metadata\" at "
        "line 0 in input file. Allowed values: on|off|true|false|yes|no"
    )
}

/**
 * @brief tests parsing the "async_output" command
 *
 */
TEST_F(TestInputFileReader, parseAsyncOutput)
{
    OutputFileSettings outputFileSettings;
    EXPECT_TRUE(outputFileSettings.get_asyncOutput());
    EXPECT_TRUE(outputFileSettings.get_asyncOutput());
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("async_output"));
    const auto &parseFunc = funcMap.at("async_output");

    parseFunc({"async_output", "=", "false"}, 0);
    EXPECT_FALSE(outputFileSettings.get_asyncOutput());
    EXPECT_FALSE(outputFileSettings.get_asyncOutput());

    _clearParser(parser);

    parseFunc({"async_output", "=", "true"}, 0);
    EXPECT_TRUE(outputFileSettings.get_asyncOutput());
    EXPECT_TRUE(outputFileSettings.get_asyncOutput());
}

/**
 * @brief tests parsing the "reference_file" command
 *
 */
TEST_F(TestInputFileReader, testReferenceFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("reference_file"));
    const auto &parseFunc = funcMap.at("reference_file");

    _fileName                                   = "references.txt";
    const std::vector<std::string> lineElements = {
        "reference_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(ReferenceFile), _fileName);
}

/**
 * @brief tests parsing the "opt_file" command
 *
 */
TEST_F(TestInputFileReader, testOptFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("opt_file"));
    const auto &parseFunc = funcMap.at("opt_file");

    _fileName                                   = "optimization.txt";
    const std::vector<std::string> lineElements = {"opt_file", "=", _fileName};
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(OptimizationFile), _fileName);
}

TEST_F(TestInputFileReader, testHessianFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("hessian_file"));
    const auto &parseFunc = funcMap.at("hessian_file");

    _fileName                                   = "hessian.txt";
    const std::vector<std::string> lineElements = {
        "hessian_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(HessianFile), _fileName);
}

TEST_F(TestInputFileReader, testHessianInfoFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("hessian_info_file"));
    const auto &parseFunc = funcMap.at("hessian_info_file");

    _fileName                                   = "hessian_info.txt";
    const std::vector<std::string> lineElements = {
        "hessian_info_file",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(HessianInfoFile), _fileName);
}

/**
 * @brief tests parsing the "enhanced-sampling-output" command
 *
 */
TEST_F(TestInputFileReader, testEnhancedSamplingOutputFileName)
{
    OutputFileSettings       outputFileSettings;
    input::OutputInputParser parser(outputFileSettings);
    const auto               funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("enhanced-sampling-output"));
    const auto &parseFunc = funcMap.at("enhanced-sampling-output");

    _fileName                             = "enhanced-sampling.txt";
    std::vector<std::string> lineElements = {
        "enhanced-sampling-output",
        "=",
        _fileName
    };
    parseFunc(lineElements, 0);
    EXPECT_EQ(outputFileSettings.getFileName(CvFile), _fileName);
}
