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

#include "testRestartFileReader.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "generalSettings.hpp"
#include "moldescriptorReader.hpp"
#include "restartFileReader.hpp"
#include "restartFileSection.hpp"
#include "throwWithMessage.hpp"
#include "timingsSettings.hpp"
#include "units.hpp"
#include "version.hpp"

/**
 * @brief tests determineSection base on the first element of the line
 *
 */
TEST_F(TestRstFileReader, determineSection)
{
    std::string fileName = "examples/setup/h2o_qmcfc.rst";
    input::restartFile::RestartFileReader rstFileReader(fileName);

    auto  lineElements = std::vector<std::string>{"sTeP", "1"};
    auto *section      = rstFileReader.determineSection(lineElements);
    EXPECT_EQ(section->keyword(), "step");

    lineElements = std::vector<std::string>{"Box"};
    section      = rstFileReader.determineSection(lineElements);
    EXPECT_EQ(section->keyword(), "box");

    lineElements = std::vector<std::string>{"!META_DATA", "version", "v1.0.0"};
    section      = rstFileReader.determineSection(lineElements);
    EXPECT_EQ(section->keyword(), "!meta_data");

    lineElements = std::vector<std::string>{"notAHeaderSection"};
    section      = rstFileReader.determineSection(lineElements);
    EXPECT_EQ(section->keyword(), "");
}

/**
 * @brief test full read restart file function
 *
 */
TEST_F(TestRstFileReader, rstFileReading)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    input::molDescriptor::MoldescriptorReader moldescriptor(
        _settings.fileSettings.get_molDescriptorFile()
    );

    std::string fileName = "examples/setup/h2o-qmcf.rst";
    _settings.fileSettings.set_startFileByUser(fileName);

    moldescriptor.read(
        _engine->get_simulationBox(),
        _settings.forceFieldSettings.isNonCoulombicActive()
    );
    ASSERT_NO_THROW(
        input::restartFile::readRestartFile(
            _settings,
            _engine->get_simulationBox(),
            _engine->getLogOutput()
        )
    );
}

/**
 * @brief a start file without atoms is refused, whatever else it contains
 *
 */
TEST_F(TestRstFileReader, startFileWithoutAtomsIsRefused)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);

    const std::string fileName = "start_file_without_atoms.rst";

    for (const char *content :
         {"", "# only a comment\n\n", "Step 0\nBox 20.0 20.0 20.0\n"})
    {
        {
            std::ofstream file(fileName);
            file << content;
        }

        _settings.fileSettings.set_startFileByUser(fileName);

        ASSERT_THROW_MSG(
            input::restartFile::readRestartFile(
                _settings,
                _engine->get_simulationBox(),
                _engine->getLogOutput()
            ),
            exc::RstFileException,
            "Start file \"start_file_without_atoms.rst\" contains no atoms - a "
            "simulation needs at least one atom"
        );
    }

    std::filesystem::remove(fileName);
}

/**
 * @brief tests that reading an MD restart file writes the time step, the
 * starting step count and the number of steps to the log file
 *
 */
TEST_F(TestRstFileReader, writeStepInfoMD)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.timings.set_startingTimeByUser(2 * ps);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    _settings.fileSettings.set_startFileByUser("examples/setup/h2o-qmcf.rst");
    const auto _ = std::remove("default.log");

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );
    input::restartFile::readRestartFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getLogOutput()
    );
    _engine->getLogOutput().close();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);   // "Start File" message
    getline(file, line);   // empty line after it
    getline(file, line);
    EXPECT_EQ(line, "         Time Step:              0.5 fs");
    getline(file, line);
    EXPECT_EQ(line, "         Starting Step Count:    1232");
    getline(file, line);
    EXPECT_EQ(line, "         Number of steps:        100");
    getline(file, line);
    EXPECT_EQ(line, "         Starting Time:          2 ps");
    getline(file, line);
    EXPECT_EQ(line, "         Simulation Time of Run: 0.05 ps");
    getline(file, line);
    EXPECT_EQ(line, "         Total Simulation Time:  2.05 ps");
    getline(file, line);
    EXPECT_EQ(line, "");

    file.close();
    ASSERT_TRUE(std::remove("default.log") == 0);
}

/**
 * @brief tests that reading an optimizer restart file writes the starting
 * step count and the maximum number of optimization steps to the log file
 *
 */
TEST_F(TestRstFileReader, writeStepInfoOpt)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    _settings.fileSettings.set_startFileByUser("examples/setup/h2o-qmcf.rst");
    const auto _ = std::remove("default.log");

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );
    input::restartFile::readRestartFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getLogOutput()
    );
    _engine->getLogOutput().close();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);   // "Start File" message
    getline(file, line);   // empty line after it
    getline(file, line);
    EXPECT_EQ(line, "         Starting Step Count:                  1232");
    getline(file, line);
    EXPECT_EQ(line, "         Maximum Number of optimization steps: 100");
    getline(file, line);
    EXPECT_EQ(line, "");

    file.close();
    ASSERT_TRUE(std::remove("default.log") == 0);
}

namespace
{
    // copies the example restart file and prepends the given lines
    void writeRstFileWithHeader(
        const std::string &fileName,
        const std::string &header
    )
    {
        std::ifstream source("examples/setup/h2o-qmcf.rst");
        std::ofstream target(fileName);
        target << header << source.rdbuf();
    }
}   // namespace

/**
 * @brief the metadata line of a restart file is read into the settings
 *
 */
TEST_F(TestRstFileReader, readsMetaData)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );

    const std::string fileName = "metaDataTest.rst";
    writeRstFileWithHeader(fileName, "!META_DATA version v0.0.1\n");
    _settings.fileSettings.set_startFileByUser(fileName);

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );

    ASSERT_NO_THROW(
        input::restartFile::readRestartFile(
            _settings,
            _engine->get_simulationBox(),
            _engine->getLogOutput()
        )
    );

    EXPECT_EQ(
        _settings.generalSettings.get_restartVersion(),
        SemVer::from_string("v0.0.1")
    );
    EXPECT_EQ(_settings.timings.get_startingStepCount(), 1232);

    ASSERT_TRUE(std::remove(fileName.c_str()) == 0);
}

namespace
{
    constexpr auto *MISMATCH_TEXT = "Restart file version mismatch";

    // reads a restart file with the given restart version in its metadata and
    // returns everything that was written to stdout while reading
    std::string readWithRestartVersion(
        Settings          &settings,
        engine::Engine    &engine,
        const std::string &version
    )
    {
        settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
        settings.timings.set_timeStepByUser(0.5 * fs);
        settings.timings.set_numberOfStepsByUser(100);
        settings.fileSettings.set_molDescriptorFileByUser(
            "examples/setup/moldescriptor.dat"
        );

        const std::string filename = "restartVersionTest.rst";
        writeRstFileWithHeader(
            filename,
            "!META_DATA version " + version + "\n"
        );
        settings.fileSettings.set_startFileByUser(filename);

        input::molDescriptor::MoldescriptorReader(
            settings.fileSettings.get_molDescriptorFile()
        )
            .read(
                engine.get_simulationBox(),
                settings.forceFieldSettings.isNonCoulombicActive()
            );

        testing::internal::CaptureStdout();
        try
        {
            input::restartFile::readRestartFile(
                settings,
                engine.get_simulationBox(),
                engine.getLogOutput()
            );
        }
        catch (...)
        {
            std::ignore = testing::internal::GetCapturedStdout();
            static_cast<void>(std::remove(filename.c_str()));
            throw;
        }
        const auto output = testing::internal::GetCapturedStdout();

        static_cast<void>(std::remove(filename.c_str()));
        return output;
    }

    // version string with the same major.minor.patch as the current version
    std::string currentBaseVersion()
    {
        const auto base = CURRENT_VERSION.base();
        return std::format("v{}.{}.{}", base.major, base.minor, base.patch);
    }
}   // namespace

/**
 * @brief a restart file written by an older version only gives a warning
 *
 */
TEST_F(TestRstFileReader, olderRestartVersionWarns)
{
    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v0.0.1")
    );

    EXPECT_THAT(
        output,
        ::testing::HasSubstr(
            std::format(
                "{}: current version ({}) is greater than the restart file "
                "version (v0.0.1)",
                MISMATCH_TEXT,
                CURRENT_VERSION.to_string()
            )
        )
    );
    EXPECT_THAT(
        output,
        ::testing::HasSubstr("ignore_restart_version_mismatch")
    );
}

/**
 * @brief a restart file written by a newer version cannot be read
 *
 */
TEST_F(TestRstFileReader, newerRestartVersionThrows)
{
    EXPECT_THROW_MSG(
        readWithRestartVersion(_settings, *_engine, "v999.0.0"),
        exc::InputFileException,
        std::format(
            "{}: current version ({}) is less than the restart file version "
            "(v999.0.0). This may indicate that the restart file was created "
            "with a newer version of the software. This error can be ignored "
            "by setting the \"ignore_restart_version_mismatch\" key to true "
            "in the input file.",
            MISMATCH_TEXT,
            CURRENT_VERSION.to_string()
        )
    );
}

/**
 * @brief with ignore_restart_version_mismatch neither the warning nor the
 * error is raised
 *
 */
TEST_F(TestRstFileReader, ignoreRestartVersionMismatch)
{
    EXPECT_FALSE(_settings.generalSettings.get_ignoreRestartVersionMismatch());
    _settings.generalSettings.set_ignoreRestartVersionMismatchByUser(true);

    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v999.0.0")
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief with ignore_restart_version_mismatch an older version is not warned
 *
 */
TEST_F(TestRstFileReader, ignoreRestartVersionMismatchOlder)
{
    _settings.generalSettings.set_ignoreRestartVersionMismatchByUser(true);

    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v0.0.1")
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief the same version (the hash does not take part in the ordering)
 * neither warns nor throws
 *
 */
TEST_F(TestRstFileReader, sameRestartVersionIsSilent)
{
    std::string output;
    ASSERT_NO_THROW(
        output =
            readWithRestartVersion(_settings, *_engine, currentBaseVersion())
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief a restart file without version information is never compared
 *
 */
TEST_F(TestRstFileReader, noRestartVersionIsSilent)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    _settings.fileSettings.set_startFileByUser("examples/setup/h2o-qmcf.rst");

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );

    testing::internal::CaptureStdout();
    input::restartFile::readRestartFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getLogOutput()
    );
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

namespace
{
    constexpr auto *MISMATCH_TEXT = "Restart file version mismatch";

    // reads a restart file with the given restart version in its metadata and
    // returns everything that was written to stdout while reading
    std::string readWithRestartVersion(
        Settings          &settings,
        engine::Engine    &engine,
        const std::string &version
    )
    {
        settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
        settings.timings.set_timeStepByUser(0.5 * fs);
        settings.timings.set_numberOfStepsByUser(100);
        settings.fileSettings.set_molDescriptorFileByUser(
            "examples/setup/moldescriptor.dat"
        );

        const std::string filename = "restartVersionTest.rst";
        writeRstFileWithHeader(
            filename,
            "!META_DATA version " + version + "\n"
        );
        settings.fileSettings.set_startFileByUser(filename);

        input::molDescriptor::MoldescriptorReader(
            settings.fileSettings.get_molDescriptorFile()
        )
            .read(
                engine.get_simulationBox(),
                settings.forceFieldSettings.isNonCoulombicActive()
            );

        testing::internal::CaptureStdout();
        try
        {
            input::restartFile::readRestartFile(
                settings,
                engine.get_simulationBox(),
                engine.getLogOutput()
            );
        }
        catch (...)
        {
            std::ignore = testing::internal::GetCapturedStdout();
            static_cast<void>(std::remove(filename.c_str()));
            throw;
        }
        const auto output = testing::internal::GetCapturedStdout();

        static_cast<void>(std::remove(filename.c_str()));
        return output;
    }

    // version string with the same major.minor.patch as the current version
    std::string currentBaseVersion()
    {
        const auto base = CURRENT_VERSION.base();
        return std::format("v{}.{}.{}", base.major, base.minor, base.patch);
    }
}   // namespace

/**
 * @brief a restart file written by an older version only gives a warning
 *
 */
TEST_F(TestRstFileReader, olderRestartVersionWarns)
{
    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v0.0.1")
    );

    EXPECT_THAT(
        output,
        ::testing::HasSubstr(
            std::format(
                "{}: current version ({}) is greater than the restart file "
                "version (v0.0.1)",
                MISMATCH_TEXT,
                CURRENT_VERSION.to_string()
            )
        )
    );
    EXPECT_THAT(
        output,
        ::testing::HasSubstr("ignore_restart_version_mismatch")
    );
}

/**
 * @brief a restart file written by a newer version cannot be read
 *
 */
TEST_F(TestRstFileReader, newerRestartVersionThrows)
{
    EXPECT_THROW_MSG(
        readWithRestartVersion(_settings, *_engine, "v999.0.0"),
        exc::InputFileException,
        std::format(
            "{}: current version ({}) is less than the restart file version "
            "(v999.0.0). This may indicate that the restart file was created "
            "with a newer version of the software. This error can be ignored "
            "by setting the \"ignore_restart_version_mismatch\" key to true "
            "in the input file.",
            MISMATCH_TEXT,
            CURRENT_VERSION.to_string()
        )
    );
}

/**
 * @brief with ignore_restart_version_mismatch neither the warning nor the
 * error is raised
 *
 */
TEST_F(TestRstFileReader, ignoreRestartVersionMismatch)
{
    EXPECT_FALSE(_settings.generalSettings.get_ignoreRestartVersionMismatch());
    _settings.generalSettings.set_ignoreRestartVersionMismatchByUser(true);

    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v999.0.0")
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief with ignore_restart_version_mismatch an older version is not warned
 *
 */
TEST_F(TestRstFileReader, ignoreRestartVersionMismatchOlder)
{
    _settings.generalSettings.set_ignoreRestartVersionMismatchByUser(true);

    std::string output;
    ASSERT_NO_THROW(
        output = readWithRestartVersion(_settings, *_engine, "v0.0.1")
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief the same version (the hash does not take part in the ordering)
 * neither warns nor throws
 *
 */
TEST_F(TestRstFileReader, sameRestartVersionIsSilent)
{
    std::string output;
    ASSERT_NO_THROW(
        output =
            readWithRestartVersion(_settings, *_engine, currentBaseVersion())
    );
    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief a restart file without version information is never compared
 *
 */
TEST_F(TestRstFileReader, noRestartVersionIsSilent)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    _settings.fileSettings.set_startFileByUser("examples/setup/h2o-qmcf.rst");

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );

    testing::internal::CaptureStdout();
    input::restartFile::readRestartFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getLogOutput()
    );
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_THAT(output, ::testing::Not(::testing::HasSubstr(MISMATCH_TEXT)));
}

/**
 * @brief a restart file without metadata leaves the restart version invalid
 *
 */
TEST_F(TestRstFileReader, noMetaDataKeepsVersionInvalid)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    _settings.fileSettings.set_startFileByUser("examples/setup/h2o-qmcf.rst");

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );
    input::restartFile::readRestartFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->getLogOutput()
    );

    EXPECT_FALSE(isValid(_settings.generalSettings.get_restartVersion()));
}

/**
 * @brief a malformed metadata line makes reading the restart file fail
 *
 */
TEST_F(TestRstFileReader, malformedMetaDataThrows)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100);
    _settings.fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );

    const std::string fileName = "malformedMetaDataTest.rst";
    writeRstFileWithHeader(fileName, "!META_DATA colour red\n");
    _settings.fileSettings.set_startFileByUser(fileName);

    input::molDescriptor::MoldescriptorReader(
        _settings.fileSettings.get_molDescriptorFile()
    )
        .read(
            _engine->get_simulationBox(),
            _settings.forceFieldSettings.isNonCoulombicActive()
        );

    EXPECT_THROW_MSG(
        input::restartFile::readRestartFile(
            _settings,
            _engine->get_simulationBox(),
            _engine->getLogOutput()
        ),
        exc::RstFileException,
        "Unrecognized metadata key 'colour' at line 1"
    );

    ASSERT_TRUE(std::remove(fileName.c_str()) == 0);
}
