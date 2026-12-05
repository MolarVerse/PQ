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

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "exceptions.hpp"
#include "testBeginEnd.hpp"
#include "throwWithMessage.hpp"

namespace
{
    using Log = std::vector<std::string>;

    template <ExceptionType E>
    std::unique_ptr<TestSection<E>> makeSection(
        const std::string &fileName,
        const std::string &title,
        Log               *log,
        bool               headerOnly
    )
    {
        return std::make_unique<DummySection<E>>(
            fileName,
            title,
            log,
            headerOnly,
            true,
            true
        );
    }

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
}   // namespace

/**
 * @brief sections are registered in order and their titles become known
 */
TEST_F(TestBeginEndFile, addSection)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);

    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "second",
            nullptr,
            false
        )
    );

    const auto &sections = TestBeginEndReaderUtils::getSections(reader);
    ASSERT_EQ(sections.size(), 2);
    EXPECT_EQ(sections[0]->getTitle(), "first");
    EXPECT_EQ(sections[1]->getTitle(), "second");
}

/**
 * @brief adding two sections with the same title is a developer error
 */
TEST_F(TestBeginEndFile, addSectionDuplicate)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );

    expectInternalException(
        [&]
        {
            TestBeginEndReaderUtils::addSection(
                reader,
                makeSection<ExceptionType::InternalError>(
                    _fileName,
                    "first",
                    nullptr,
                    false
                )
            );
        },
        "Section with title first already exists when setting up reader for "
        "file " +
            _fileName + "!"
    );
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 1);
}

/**
 * @brief a section cannot be added if its title was registered as a possible
 * section name before
 */
TEST_F(TestBeginEndFile, addSectionAfterPossibleSectionName)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addPossibleSectionName(reader, "first");

    expectInternalException(
        [&]
        {
            TestBeginEndReaderUtils::addSection(
                reader,
                makeSection<ExceptionType::InternalError>(
                    _fileName,
                    "first",
                    nullptr,
                    false
                )
            );
        },
        "Section with title first already exists"
    );
    EXPECT_TRUE(TestBeginEndReaderUtils::getSections(reader).empty());
}

/**
 * @brief possible section names can only be registered once
 */
TEST_F(TestBeginEndFile, addPossibleSectionNameDuplicate)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );

    EXPECT_NO_THROW(
        TestBeginEndReaderUtils::addPossibleSectionName(reader, "other")
    );

    for (const auto *name : {"other", "first"})
    {
        expectInternalException(
            [&]
            { TestBeginEndReaderUtils::addPossibleSectionName(reader, name); },
            "Possible section name " + std::string(name) +
                " already exists when setting up reader for file " + _fileName +
                "!"
        );
    }
}

/**
 * @brief determineSection finds sections by title, ignoring case and treating
 * dashes as underscores
 */
TEST_F(TestBeginEndFile, determineSection)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "with_underscore",
            nullptr,
            false
        )
    );

    const auto *section =
        TestBeginEndReaderUtils::determineSection(reader, {"First"});
    EXPECT_EQ(section->getTitle(), "first");

    const auto *section1 = TestBeginEndReaderUtils::determineSection(
        reader,
        {"WITH-UNDERSCORE", "ignored"}
    );
    EXPECT_EQ(section1->getTitle(), "with_underscore");
}

/**
 * @brief unknown titles, titles that are only possible names and titles that
 * were already found are reported differently
 */
TEST_F(TestBeginEndFile, determineSectionErrors)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );
    TestBeginEndReaderUtils::addPossibleSectionName(reader, "possible");

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"nope"}),
        exc::CriticalException<ExceptionType::InternalError>,
        "Unknown section \"nope\" in file \"" + _fileName + "\""
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"Possible"}),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section with title \"Possible\" is a valid Section for file \"" +
            _fileName +
            "\", but with the current configuration it cannot be "
            "used"
    );

    auto *section =
        TestBeginEndReaderUtils::determineSection(reader, {"first"});
    TestBeginEndReaderUtils::deleteSection(reader, section);

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"FIRST"}),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section with title \"FIRST\" has already been parsed in file \"" +
            _fileName + "\""
    );
}

/**
 * @brief deleting a section removes exactly this section
 */
TEST_F(TestBeginEndFile, deleteSection)
{
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "second",
            nullptr,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "third",
            nullptr,
            false
        )
    );

    auto *section =
        TestBeginEndReaderUtils::determineSection(reader, {"second"});
    TestBeginEndReaderUtils::deleteSection(reader, section);

    const auto &sections = TestBeginEndReaderUtils::getSections(reader);
    ASSERT_EQ(sections.size(), 2);
    EXPECT_EQ(sections[0]->getTitle(), "first");
    EXPECT_EQ(sections[1]->getTitle(), "third");
}

/**
 * @brief reading a file that does not exist neither throws nor consumes any
 * section
 */
TEST_F(TestBeginEndFile, readFileDoesNotExist)
{
    TestReader<ExceptionType::InternalError> reader("doesNotExist.txt");
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            "doesNotExist.txt",
            "first",
            nullptr,
            false
        )
    );

    EXPECT_NO_THROW(reader.read());
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 1);
}

/**
 * @brief reading an empty file or a file with only comments and blank lines
 * does nothing
 */
TEST_F(TestBeginEndFile, readEmptyAndCommentOnlyFile)
{
    _write("\n   \n# only a comment\n  # another one\n");

    Log                                      log;
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            &log,
            false
        )
    );

    EXPECT_NO_THROW(reader.read());
    EXPECT_TRUE(log.empty());
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 1);
}

/**
 * @brief sections are processed in the order of the file (independent of the
 * order of registration) and each is deleted after it was processed
 */
TEST_F(TestBeginEndFile, readProcessesSectionsInFileOrder)
{
    _write(
        "# leading comment\n"
        "\n"
        "SECOND extra\n"
        "1 2 # inline comment\n"
        "\n"
        "END\n"
        "first\n"
        "3 4\n"
        "5 6\n"
        "end\n"
    );

    Log                                      log;
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            &log,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "second",
            &log,
            false
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "third",
            &log,
            false
        )
    );

    EXPECT_NO_THROW(reader.read());

    EXPECT_THAT(
        log,
        ::testing::ElementsAre(
            "second:header: SECOND extra",
            "second:line: 1 2",
            "first:header: first",
            "first:line: 3 4",
            "first:line: 5 6"
        )
    );

    const auto &remaining = TestBeginEndReaderUtils::getSections(reader);
    ASSERT_EQ(remaining.size(), 1);
    EXPECT_EQ(remaining[0]->getTitle(), "third");
}

/**
 * @brief header only sections consume just the header line
 */
TEST_F(TestBeginEndFile, readHeaderOnlySection)
{
    _write(
        "single 1 2 3\n"
        "multi\n"
        "4 5\n"
        "end\n"
    );

    Log                                      log;
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "single",
            &log,
            true
        )
    );
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "multi",
            &log,
            false
        )
    );

    EXPECT_NO_THROW(reader.read());
    EXPECT_THAT(
        log,
        ::testing::ElementsAre(
            "single:header: single 1 2 3",
            "multi:header: multi",
            "multi:line: 4 5"
        )
    );
    EXPECT_TRUE(TestBeginEndReaderUtils::getSections(reader).empty());
}

/**
 * @brief a section keyword occurring twice in the file throws
 */
TEST_F(TestBeginEndFile, readDuplicateSection)
{
    _write("first\n1\nend\nfirst\n2\nend\n");

    Log                                      log;
    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            &log,
            false
        )
    );

    EXPECT_THROW_MSG(
        reader.read(),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section with title \"first\" has already been parsed in file \"" +
            _fileName + "\""
    );
    EXPECT_THAT(
        log,
        ::testing::ElementsAre("first:header: first", "first:line: 1")
    );
}

/**
 * @brief an unknown keyword in the file throws
 */
TEST_F(TestBeginEndFile, readUnknownSection)
{
    _write("first\n1\nend\nunknown\n");

    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );

    EXPECT_THROW_MSG(
        reader.read(),
        exc::CriticalException<ExceptionType::InternalError>,
        "Unknown section \"unknown\" in file \"" + _fileName + "\""
    );
}

/**
 * @brief a keyword that is only a possible section name cannot be read
 */
TEST_F(TestBeginEndFile, readUnusableSection)
{
    _write("possible\n1\nend\n");

    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addPossibleSectionName(reader, "possible");

    EXPECT_THROW_MSG(
        reader.read(),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section with title \"possible\" is a valid Section for file \"" +
            _fileName +
            "\", but with the current configuration it cannot be "
            "used"
    );
}

/**
 * @brief errors of a section propagate through the reader
 */
TEST_F(TestBeginEndFile, readSectionWithoutEnd)
{
    _write("first\n1\n");

    TestReader<ExceptionType::InternalError> reader(_fileName);
    TestBeginEndReaderUtils::addSection(
        reader,
        makeSection<ExceptionType::InternalError>(
            _fileName,
            "first",
            nullptr,
            false
        )
    );

    EXPECT_THROW_MSG(
        reader.read(),
        exc::CriticalException<ExceptionType::InternalError>,
        "Section first section ended abnormally in file " + _fileName + "!"
    );
}
