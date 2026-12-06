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

#ifndef TESTS__INCLUDE__INPUT__TEST_BEGIN_END_HPP
#define TESTS__INCLUDE__INPUT__TEST_BEGIN_END_HPP

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "exceptionTypes.hpp"
#include "input/common/beginEndReader.hpp"
#include "input/common/beginEndSection.hpp"

template <ExceptionType T>
using TestReader = input::BeginEndReader<T>;
template <ExceptionType T>
using TestSection = input::BeginEndSection<T>;

/**
 * @class DummySection
 *
 * @brief minimal concrete section to test the BeginEndReader and
 * BeginEndSection base classes
 *
 * @details every processed header and data line is appended to a log owned by
 * the test, so it can be inspected after the reader deleted the section. The
 * header/section processing can either be overridden (and logged) or fall
 * through to the base class implementation.
 */
template <ExceptionType T>
class DummySection : public TestSection<T>
{
   public:
    std::string               title;
    std::vector<std::string> *log;
    bool                      headerOnly;
    bool                      overrideHeader;
    bool                      overrideSection;

    DummySection(
        const std::string        &fileName,
        std::string               sectionTitle,
        std::vector<std::string> *logLines,
        bool                      isHeaderOnly,
        bool                      overridesHeader,
        bool                      overridesSection
    );

    [[nodiscard]]
    std::string getTitle() const override;

   protected:
    [[nodiscard]]
    bool _isHeaderOnly() const override;

    void _processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const override;

    void _processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const override;

   private:
    void _log(
        const std::string              &kind,
        const std::vector<std::string> &lineElements
    ) const;
};

template <ExceptionType T>
DummySection<T>::DummySection(
    const std::string        &fileName,
    std::string               sectionTitle,
    std::vector<std::string> *logLines,
    bool                      isHeaderOnly,
    bool                      overridesHeader,
    bool                      overridesSection
)
    : TestSection<T>(fileName),
      title(std::move(sectionTitle)),
      log(logLines),
      headerOnly(isHeaderOnly),
      overrideHeader(overridesHeader),
      overrideSection(overridesSection)
{
}

template <ExceptionType T>
[[nodiscard]]
std::string DummySection<T>::getTitle() const
{
    return title;
}

template <ExceptionType T>
[[nodiscard]]
bool DummySection<T>::_isHeaderOnly() const
{
    return headerOnly;
}

template <ExceptionType T>
void DummySection<T>::_processHeader(
    const std::vector<std::string> &lineElements,
    size_t                          lineNumber
) const
{
    if (!overrideHeader)
    {
        TestSection<T>::_processHeader(lineElements, lineNumber);
        return;
    }
    _log("header", lineElements);
}

template <ExceptionType T>
void DummySection<T>::_processSection(
    const std::vector<std::string> &lineElements,
    size_t                          lineNumber
) const
{
    if (!overrideSection)
    {
        TestSection<T>::_processSection(lineElements, lineNumber);
        return;
    }
    _log("line", lineElements);
}

template <ExceptionType T>
void DummySection<T>::_log(
    const std::string              &kind,
    const std::vector<std::string> &lineElements
) const
{
    if (log == nullptr)
    {
        return;
    }

    auto entry = title + ":" + kind + ":";
    for (const auto &element : lineElements)
    {
        entry += " " + element;
    }
    log->push_back(entry);
}

/**
 * @class TestBeginEndFile
 *
 * @brief fixture that writes a temporary file and removes it afterwards
 */
class TestBeginEndFile : public ::testing::Test
{
   protected:
    std::string _fileName = "beginEndTest.txt";

    void TearDown() override;

    void _write(const std::string &content) const;
};

inline void TestBeginEndFile::TearDown()
{
    static_cast<void>(std::filesystem::remove(_fileName));
}

inline void TestBeginEndFile::_write(const std::string &content) const
{
    std::ofstream outputStream(_fileName.c_str());
    outputStream << content;
}

struct TestBeginEndReaderUtils
{
    template <ExceptionType T>
    static const std::vector<std::unique_ptr<TestSection<T>>> &getSections(
        input::BeginEndReader<T> &reader
    );

    template <ExceptionType T>
    static void addSection(
        input::BeginEndReader<T>                             &reader,
        std::type_identity_t<std::unique_ptr<TestSection<T>>> section
    );

    template <ExceptionType T>
    static void addPossibleSectionName(
        input::BeginEndReader<T> &reader,
        const std::string        &sectionName
    );

    template <ExceptionType T>
    static TestSection<T> *determineSection(
        input::BeginEndReader<T>       &reader,
        const std::vector<std::string> &keywords
    );

    template <ExceptionType T>
    static void deleteSection(
        input::BeginEndReader<T> &reader,
        const TestSection<T>     *section
    );
};

template <ExceptionType T>
const std::vector<std::unique_ptr<TestSection<T>>> &TestBeginEndReaderUtils::
    getSections(input::BeginEndReader<T> &reader)
{
    return reader._sections;
}

template <ExceptionType T>
void TestBeginEndReaderUtils::addSection(
    input::BeginEndReader<T>                             &reader,
    std::type_identity_t<std::unique_ptr<TestSection<T>>> section
)
{
    reader._addSection(std::move(section));
}

template <ExceptionType T>
void TestBeginEndReaderUtils::addPossibleSectionName(
    input::BeginEndReader<T> &reader,
    const std::string        &sectionName
)
{
    reader._addPossibleSectionName(sectionName);
}

template <ExceptionType T>
TestSection<T> *TestBeginEndReaderUtils::determineSection(
    input::BeginEndReader<T>       &reader,
    const std::vector<std::string> &keywords
)
{
    return reader._determineSection(keywords);
}

template <ExceptionType T>
void TestBeginEndReaderUtils::deleteSection(
    input::BeginEndReader<T> &reader,
    const TestSection<T>     *section
)
{
    reader._deleteSection(section);
}

struct TestBeginEndSectionUtils
{
    template <ExceptionType T>
    static void processSection(
        TestSection<T>                 &section,
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    );

    template <ExceptionType T>
    static void processHeader(
        TestSection<T>                 &section,
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    );

    template <ExceptionType T>
    static void endedNormally(TestSection<T> &section, bool endedNormally);
};

template <ExceptionType T>
void TestBeginEndSectionUtils::processSection(
    TestSection<T>                 &section,
    const std::vector<std::string> &lineElements,
    size_t                          lineNumber
)
{
    section._processSection(lineElements, lineNumber);
}

template <ExceptionType T>
void TestBeginEndSectionUtils::processHeader(
    TestSection<T>                 &section,
    const std::vector<std::string> &lineElements,
    size_t                          lineNumber
)
{
    section._processHeader(lineElements, lineNumber);
}

template <ExceptionType T>
void TestBeginEndSectionUtils::endedNormally(
    TestSection<T> &section,
    bool            endedNormally
)
{
    section._endedNormally(endedNormally);
}

#endif   // TESTS__INCLUDE__INPUT__TEST_BEGIN_END_HPP
