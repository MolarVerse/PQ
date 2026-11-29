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

#ifndef INPUT__INPUT_FILE_PARSER__INPUT_FILE_PARSER_HPP
#define INPUT__INPUT_FILE_PARSER__INPUT_FILE_PARSER_HPP

#include <cstddef>
#include <string>

#include "inputRegistry.hpp"

class TestInputFileReader;

namespace input
{

    /**
     * @class InputFileParser
     *
     * @brief Base class for parsing the input file
     *
     */
    class InputFileParser
    {
        friend class ::TestInputFileReader;

       private:
        InputRegistry _registry;

       public:
        // the derived parsers are owned through
        // std::unique_ptr<InputFileParser> (InputFileReader::_parsers), so the
        // destructor has to be virtual
        InputFileParser()                                   = default;
        virtual ~InputFileParser()                          = default;
        InputFileParser(const InputFileParser &)            = default;
        InputFileParser(InputFileParser &&)                 = default;
        InputFileParser &operator=(const InputFileParser &) = default;
        InputFileParser &operator=(InputFileParser &&)      = default;

        [[nodiscard]]
        InputRegistry &getRegistry();

        [[nodiscard]]
        const InputRegistry &getRegistry() const;

       private:
        void _clear();
    };

}   // namespace input

#endif   // INPUT__INPUT_FILE_PARSER__INPUT_FILE_PARSER_HPP
