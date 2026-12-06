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

#include <gmock/gmock.h>

#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "exceptionTypes.hpp"
#include "exceptions.hpp"
#include "testBeginEnd.hpp"
#include "throwWithMessage.hpp"

namespace
{
    void expectInternalException(
        const std::function<void()> &callable,
        const std::string           &message
    )
    {
        try
        {
            callable();
            FAIL() << "Expected an InternalException, nothing was thrown";
        }
        catch (const exc::InternalException &exception)
        {
            EXPECT_THAT(
                std::string{exception.what()},
                ::testing::HasSubstr(message)
            );
        }
    }

    std::vector<std::string> readHeader(std::fstream &file)
    {
        auto header = std::vector<std::string>{""};
        getline(file, header[0]);
        return header;
    }
}   // namespace

/**
 * @brief the header has to match the title (case and dash insensitive)
 */
TEST_F(TestBeginEndFile, processHeaderTitle)
{
    DummySection<ExceptionType::InternalError>
        section(_fileName, "my_title", nullptr, false, false, false);

    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(section, {"my_title"}, 1)
    );
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(section, {"My-Title"}, 1)
    );
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(
            section,
            {"MY_TITLE", "extra"},
            1
        )
    );
}

/**
 * @brief a wrong or missing header keyword throws with line and file name
 */
TEST_F(TestBeginEndFile, processHeaderWrongTitle)
{
    DummySection<ExceptionType::InternalError>
        section(_fileName, "my_title", nullptr, false, false, false);

    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(section, {"other"}, 3),
        exc::CriticalException<ExceptionType::InternalError>,
        "Expected section my_title not found at line 3 in file " + _fileName +
            "!"
    );
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(section, {}, 4),
        exc::CriticalException<ExceptionType::InternalError>,
        "Expected section my_title not found at line 4 in file " + _fileName +
            "!"
    );
}

/**
 * @brief a header only section that does not override _processHeader is a
 * developer error
 */
TEST_F(TestBeginEndFile, baseProcessHeaderOfHeaderOnlySection)
{
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", nullptr, true, false, false);

    expectInternalException(
        [&] { TestBeginEndSectionUtils::processHeader(section, {"dummy"}, 1); },
        "Header only section dummy encountered in file " + _fileName + "!"
    );
}

/**
 * @brief a section that is not header only and does not override
 * _processSection is a developer error, a header only one is a no-op
 */
TEST_F(TestBeginEndFile, baseProcessSection)
{
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", nullptr, false, true, false);

    expectInternalException(
        [&]
        { TestBeginEndSectionUtils::processSection(section, {"1", "2"}, 1); },
        "Section dummy encountered in file " + _fileName +
            ", but it is not a header only section!"
    );

    DummySection<ExceptionType::InternalError>
        headerOnlySection(_fileName, "dummy", nullptr, true, true, false);
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processSection(
            headerOnlySection,
            {"1", "2"},
            1
        )
    );
}

/**
 * @brief endedNormally reports the title and file name of the section
 */
TEST_F(TestBeginEndFile, endedNormally)
{
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", nullptr, false, true, true);

    EXPECT_NO_THROW(TestBeginEndSectionUtils::endedNormally(section, true));
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(section, false),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section dummy section ended abnormally in file " + _fileName + "!"
    );
}

/**
 * @brief process reads until "end" (any case), skipping empty lines and
 * comments, and keeps track of the line number
 */
TEST_F(TestBeginEndFile, processSkipsCommentsAndBlankLines)
{
    _write(
        "dummy\n"
        "1 2\n"
        "\n"
        "# a comment\n"
        "3 4 # inline comment\n"
        "EnD\n"
        "should not be read\n"
    );

    std::vector<std::string> log;
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", &log, false, true, true);

    std::fstream file(_fileName.c_str());
    const auto   header = readHeader(file);

    size_t lineNumber = 1;
    EXPECT_NO_THROW(section.process(header, lineNumber, file));

    EXPECT_EQ(lineNumber, 6);
    EXPECT_THAT(
        log,
        ::testing::ElementsAre(
            "dummy:header: dummy",
            "dummy:line: 1 2",
            "dummy:line: 3 4"
        )
    );

    // the rest of the file is left untouched
    std::string rest;
    getline(file, rest);
    EXPECT_EQ(rest, "should not be read");
}

/**
 * @brief a section that is not terminated by "end" throws
 */
TEST_F(TestBeginEndFile, processWithoutEnd)
{
    _write("dummy\n1 2\n");

    std::vector<std::string> log;
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", &log, false, true, true);

    std::fstream file(_fileName.c_str());
    const auto   header = readHeader(file);

    size_t lineNumber = 1;
    EXPECT_THROW_MSG(
        section.process(header, lineNumber, file),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section dummy section ended abnormally in file " + _fileName + "!"
    );
    EXPECT_EQ(log.size(), 2);
}

/**
 * @brief a header only section processes the header and returns without
 * touching the file
 */
TEST_F(TestBeginEndFile, processHeaderOnlySection)
{
    _write("dummy\n1 2\nend\n");

    std::vector<std::string> log;
    DummySection<ExceptionType::InternalError>
        section(_fileName, "dummy", &log, true, true, true);

    std::fstream file(_fileName.c_str());
    const auto   header         = readHeader(file);
    const auto   positionBefore = file.tellg();

    size_t lineNumber = 1;
    EXPECT_NO_THROW(section.process(header, lineNumber, file));

    EXPECT_EQ(lineNumber, 1);
    EXPECT_THAT(log, ::testing::ElementsAre("dummy:header: dummy"));
    EXPECT_EQ(file.tellg(), positionBefore);
}
