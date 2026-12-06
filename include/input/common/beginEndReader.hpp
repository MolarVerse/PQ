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

#ifndef INPUT__COMMON__BEGIN_END_READER_HPP
#define INPUT__COMMON__BEGIN_END_READER_HPP

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "exceptionTypes.hpp"

struct TestBeginEndReaderUtils;

namespace input
{
    template <ExceptionType Exception>
    class BeginEndSection;

    template <ExceptionType Exception>
    class BeginEndReader
    {
       private:
        std::string                                              _filename;
        std::vector<std::unique_ptr<BeginEndSection<Exception>>> _sections;
        std::unordered_set<std::string> _possibleSectionNames;
        std::unordered_set<std::string> _parsedSectionNames;

       public:
        explicit BeginEndReader(std::string filename);
        virtual ~BeginEndReader();

        void read();

       protected:
        void _addSection(std::unique_ptr<BeginEndSection<Exception>> section);
        void _addPossibleSectionName(const std::string &sectionName);

       private:
        void _deleteSection(const BeginEndSection<Exception> *section);

        [[nodiscard]]
        BeginEndSection<Exception> *_determineSection(
            const std::vector<std::string> &lineElements
        );

        friend struct ::TestBeginEndReaderUtils;
    };
}   // namespace input

#endif   // INPUT__COMMON__BEGIN_END_READER_HPP
