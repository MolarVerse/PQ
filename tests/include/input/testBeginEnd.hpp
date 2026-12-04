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
        std::string               title,
        std::vector<std::string> *log             = nullptr,
        bool                      headerOnly      = false,
        bool                      overrideHeader  = true,
        bool                      overrideSection = true
    )
        : TestSection<T>(fileName),
          title(std::move(title)),
          log(log),
          headerOnly(headerOnly),
          overrideHeader(overrideHeader),
          overrideSection(overrideSection)
    {
    }

    [[nodiscard]]
    std::string getTitle() const override
    {
        return title;
    }

   protected:
    [[nodiscard]]
    bool _isHeaderOnly() const override
    {
        return headerOnly;
    }

    void _processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const override
    {
        if (!overrideHeader)
        {
            TestSection<T>::_processHeader(lineElements, lineNumber);
            return;
        }
        _log("header", lineElements);
    }

    void _processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const override
    {
        if (!overrideSection)
        {
            TestSection<T>::_processSection(lineElements, lineNumber);
            return;
        }
        _log("line", lineElements);
    }

   private:
    void _log(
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
};

/**
 * @class TestBeginEndFile
 *
 * @brief fixture that writes a temporary file and removes it afterwards
 */
class TestBeginEndFile : public ::testing::Test
{
   protected:
    std::string _fileName = "beginEndTest.txt";

    void TearDown() override
    {
        static_cast<void>(std::filesystem::remove(_fileName));
    }

    void _write(const std::string &content) const
    {
        std::ofstream outputStream(_fileName.c_str());
        outputStream << content;
    }
};

struct TestBeginEndReaderUtils
{
    template <ExceptionType T>
    static const std::vector<std::unique_ptr<TestSection<T>>> &getSections(
        input::BeginEndReader<T> &reader
    )
    {
        return reader._sections;
    }

    template <ExceptionType T>
    static void addSection(
        input::BeginEndReader<T>       &reader,
        std::unique_ptr<TestSection<T>> section
    )
    {
        reader._addSection(std::move(section));
    }

    template <ExceptionType T>
    static void addPossibleSectionName(
        input::BeginEndReader<T> &reader,
        const std::string        &sectionName
    )
    {
        reader._addPossibleSectionName(sectionName);
    }

    template <ExceptionType T>
    static TestSection<T> *determineSection(
        input::BeginEndReader<T>       &reader,
        const std::vector<std::string> &keywords
    )
    {
        return reader._determineSection(keywords);
    }

    template <ExceptionType T>
    static void deleteSection(
        input::BeginEndReader<T> &reader,
        const TestSection<T>     *section
    )
    {
        reader._deleteSection(section);
    }
};

struct TestBeginEndSectionUtils
{
    template <ExceptionType T>
    static void processSection(
        TestSection<T>                 &section,
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        section._processSection(lineElements, lineNumber);
    }

    template <ExceptionType T>
    static void processHeader(
        TestSection<T>                 &section,
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        section._processHeader(lineElements, lineNumber);
    }

    template <ExceptionType T>
    static void endedNormally(TestSection<T> &section, bool endedNormally)
    {
        section._endedNormally(endedNormally);
    }
};

#endif   // TESTS__INCLUDE__INPUT__TEST_BEGIN_END_HPP
