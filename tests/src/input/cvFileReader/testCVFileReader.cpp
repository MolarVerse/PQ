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

#include "cvs/cvInfo/cvSettings.hpp"
#include "exceptions.hpp"
#include "settings.hpp"
#include "strongTypes.hpp"
#include "testCVFile.hpp"
#include "throwWithMessage.hpp"

class TestCVFileReader : public TestCVFile
{
};

/**
 * @brief a file with both sections fills both managers
 */
TEST_F(TestCVFileReader, completeFile)
{
    _read(
        "cvs\n"
        "bond distance atoms=1,2\n"
        "bend angle atoms=1,2,3\n"
        "end\n"
        "\n"
        "bias\n"
        "harmonic cv=bond target=1.5 k=100\n"
        "harmonic cv=bend target=109.5 k=50\n"
        "end\n"
    );

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bend")).has_value());
    EXPECT_EQ(_biasSpecManager.get_specs().size(), 2);
}

/**
 * @brief an empty file, or one with only comments, defines nothing
 */
TEST_F(TestCVFileReader, emptyFile)
{
    EXPECT_NO_THROW(_read(""));
    EXPECT_TRUE(_biasSpecManager.get_specs().empty());

    EXPECT_NO_THROW(_read("# nothing here\n\n   \n# at all\n"));
    EXPECT_TRUE(_biasSpecManager.get_specs().empty());
}

/**
 * @brief a file with CVs only is fine: the CVs are available without a bias
 */
TEST_F(TestCVFileReader, cvsWithoutBias)
{
    _read("cvs\nbond distance atoms=1,2\nend\n");

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_TRUE(_biasSpecManager.get_specs().empty());
}

/**
 * @brief the managers are shared: CVs defined earlier are known to the file
 */
TEST_F(TestCVFileReader, preexistingCVs)
{
    _cvSpecManager.addCVSpec(
        {.label = CVLabel("known"),
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{1}}}}
    );

    _read("bias\nharmonic cv=known target=1 k=1\nend\n");

    EXPECT_EQ(_biasSpecManager.get_specs().size(), 1);
}

/**
 * @brief a CV of an earlier read cannot be defined again
 */
TEST_F(TestCVFileReader, preexistingLabel)
{
    _cvSpecManager.addCVSpec(
        {.label = CVLabel("bond"),
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{1}}}}
    );

    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=3,4\nend\n"),
        exc::CVFileException,
        "Line 2: CV with label 'bond' already exists in registry"
    );
}

/**
 * @brief a section that is not part of the CV file is refused
 */
TEST_F(TestCVFileReader, unknownSection)
{
    EXPECT_THROW_MSG(
        _read("restraints\nend\n"),
        exc::CVFileException,
        "Unknown section \"restraints\" in file \"" + _fileName + "\""
    );
}

/**
 * @brief every section may appear only once
 */
TEST_F(TestCVFileReader, repeatedSection)
{
    EXPECT_THROW_MSG(
        _read("cvs\nend\ncvs\nend\n"),
        exc::CVFileException,
        "Section with title \"cvs\" has already been parsed in file \"" +
            _fileName + "\""
    );
    EXPECT_THROW_MSG(
        _read("bias\nend\nbias\nend\n"),
        exc::CVFileException,
        "Section with title \"bias\" has already been parsed in file \"" +
            _fileName + "\""
    );
}

/**
 * @brief an error in the CV section stops the reading before the bias is
 * checked
 */
TEST_F(TestCVFileReader, errorInTheCVsComesFirst)
{
    EXPECT_THROW_MSG(
        _read(
            "cvs\nbond distance atoms=1\nend\n"
            "bias\nharmonic cv=missing target=1 k=1\nend\n"
        ),
        exc::CVFileException,
        "CVInputFile line 2: CV 'bond': expected 2 atoms, got 1"
    );
}

/**
 * @brief a CV file is ignored as long as enhanced sampling is off
 */
TEST_F(TestCVFileReader, readCVFileInactive)
{
    _write("cvs\nbond distance atoms=1,2\nend\n");

    Settings settings;
    settings.fileSettings.set_cvFileByUser(_fileName);

    input::cv::readCVFile(settings, _cvSpecManager, _biasSpecManager);

    EXPECT_TRUE(_cvSpecManager.get_specs().empty());
    EXPECT_TRUE(_biasSpecManager.get_specs().empty());
}

/**
 * @brief enhanced sampling without a CV file is an error
 */
TEST_F(TestCVFileReader, readCVFileMissingKey)
{
    Settings settings;
    settings.generalSettings.set_cvsActivatedByUser(true);

    EXPECT_THROW_MSG(
        input::cv::readCVFile(settings, _cvSpecManager, _biasSpecManager),
        exc::UserInputException,
        "enhanced-sampling = on needs a CV file - please set \"cv_file\" in "
        "the input file"
    );
}

/**
 * @brief with enhanced sampling on, the file of the settings is read
 */
TEST_F(TestCVFileReader, readCVFileActive)
{
    _write(
        "cvs\nbond distance atoms=1,2\nend\n"
        "bias\nharmonic cv=bond target=1.5 k=100\nend\n"
    );

    Settings settings;
    settings.generalSettings.set_cvsActivatedByUser(true);
    settings.fileSettings.set_cvFileByUser(_fileName);

    input::cv::readCVFile(settings, _cvSpecManager, _biasSpecManager);

    EXPECT_EQ(_cvSpecManager.get_specs().size(), 1);
    EXPECT_EQ(_biasSpecManager.get_specs().size(), 1);
}
