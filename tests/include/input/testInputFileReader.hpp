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

#ifndef TESTS__INCLUDE__INPUT__TEST_INPUT_FILE_READER_HPP
#define TESTS__INCLUDE__INPUT__TEST_INPUT_FILE_READER_HPP

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "inputConverter.hpp"
#include "inputFileParser.hpp"
#include "inputFileReader.hpp"
#include "settings.hpp"

/**
 * @class KeywordFuncs
 *
 * @brief the keywords of an input file parser, each with a function that parses
 * a line of that keyword through the registry of the parser
 *
 */
class KeywordFuncs
{
   public:
    using ParseLine =
        std::function<void(const std::vector<std::string> &, std::size_t)>;

   private:
    input::InputFileParser *_inputFileParser;

   public:
    explicit KeywordFuncs(input::InputFileParser &inputFileParser);

    [[nodiscard]] bool contains(const std::string &keyword) const;

    [[nodiscard]] ParseLine at(const std::string &keyword) const;
};

inline KeywordFuncs::KeywordFuncs(input::InputFileParser &inputFileParser)
    : _inputFileParser(&inputFileParser)
{
}

inline bool KeywordFuncs::contains(const std::string &keyword) const
{
    return _inputFileParser->getRegistry().contains(keyword);
}

inline KeywordFuncs::ParseLine KeywordFuncs::at(
    const std::string &keyword
) const
{
    if (!contains(keyword))
    {
        throw std::out_of_range("unknown keyword " + keyword);
    }

    auto *inputFileParser = _inputFileParser;

    // the keyword decides which key parses the line, whatever the first
    // element of the line is
    return
        [inputFileParser,
         keyword](std::vector<std::string> lineElements, std::size_t lineNumber)
    {
        lineElements[0] = keyword;
        inputFileParser->getRegistry().parseLine(lineElements, lineNumber);
    };
}

/**
 * @brief the keywords of an input file parser with their parse functions
 *
 * @param inputFileParser the parser
 * @return KeywordFuncs
 */
inline KeywordFuncs keywordFuncs(input::InputFileParser &inputFileParser)
{
    return KeywordFuncs(inputFileParser);
}

/**
 * @class TestInputFileReader
 *
 * @brief Test fixture for testing the InputFileReader class.
 *
 */
class TestInputFileReader : public ::testing::Test
{
   protected:
    std::string _fileName;

    Settings                                _settings;
    std::unique_ptr<input::InputFileReader> _inputFileReader;

    void SetUp() override;

    void TearDown() override;

    static void _clearParser(input::InputFileParser &parser);

    void _removeFile() const;

    static auto _parseSelectionNoPython(
        input::Converter<SelectionTag> &converter,
        const std::string              &key
    );
};

inline void TestInputFileReader::SetUp()
{
    // NOTE: here the MMOPTEngine is used as dummy engine
    //       for testing the InputFileReader class
    //       The mdEngine is used only for special cases
    //       where optEngine is not supported
    _inputFileReader =
        std::make_unique<input::InputFileReader>("input.in", _settings);
}

inline void TestInputFileReader::TearDown() { _removeFile(); }

inline void TestInputFileReader::_clearParser(input::InputFileParser &parser)
{
    parser._clear();
}

inline void TestInputFileReader::_removeFile() const
{
    static_cast<void>(std::remove(_fileName.c_str()));
}

inline auto TestInputFileReader::_parseSelectionNoPython(
    input::Converter<SelectionTag> &converter,
    const std::string              &key
)
{
    const auto selection = utilities::parseIndexListNoPython(key);

    if (selection.error != SelectionError::None)
    {
        converter._selectionError = selection.error;
        return std::optional<std::vector<int>>{std::nullopt};
    }

    return std::optional<std::vector<int>>{selection.indices};
}

#endif
