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

#ifndef INPUT__COMMON__BEGIN_END_SECTION_HPP
#define INPUT__COMMON__BEGIN_END_SECTION_HPP

#include <fstream>
#include <mstd/utils/members.hpp>
#include <string>
#include <vector>

#include "exceptionTypes.hpp"

struct TestBeginEndSectionUtils;

namespace input
{
    /**
     * @brief Abstract base class representing a section in a begin-end
     * structured input file
     *
     * @details Derived classes should implement the getTitle and process
     * methods to handle specific sections of the input file.
     */
    template <ExceptionType Exception>
    class BeginEndSection
    {
       private:
        using LineElements = std::vector<std::string>;
        std::string                                  _fileName;
        std::vector<std::pair<LineElements, size_t>> _pendingLines;

       public:
        explicit BeginEndSection(std::string fileName);
        virtual ~BeginEndSection() = default;

        [[nodiscard]]
        virtual std::string getTitle() const = 0;

        void process(
            const LineElements &lineElements,
            size_t             &lineNumber,
            std::fstream       &filePointer
        );

       protected:
        virtual void _processHeader(
            const LineElements &lineElements,
            size_t              lineNumber
        ) const;

        /**
         * @brief Default implementation for processing a section
         *
         * @param lineElements Elements of the current line
         * @param lineNumber Current line number
         *
         * @throws exc::InternalException if the section is not header only
         */
        virtual void _processSection(
            const LineElements &lineElements,
            size_t              lineNumber
        );

        virtual void _processPendingSection(
            const LineElements &lineElements,
            size_t              lineNumber
        ) const;

        [[nodiscard]]
        virtual bool _isHeaderOnly() const;

        void _addPendingLine(
            const LineElements &lineElements,
            size_t              lineNumber
        );

        INTERNAL_CONST_GETTER(_fileName);

        friend struct ::TestBeginEndSectionUtils;

       private:
        void _endedNormally(bool endedNormally) const;
    };
}   // namespace input

#endif   // INPUT__COMMON__BEGIN_END_SECTION_HPP
