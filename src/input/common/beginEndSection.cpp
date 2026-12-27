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

#include "input/common/beginEndSection.hpp"

#include "exceptions.hpp"
#include "stringUtilities.hpp"

namespace input
{
    /**
     * @brief Constructs a BeginEndSection with the given file name
     *
     * @param fileName Name of the input file
     */
    template <ExceptionType Exception>
    BeginEndSection<Exception>::BeginEndSection(std::string fileName)
        : _fileName(std::move(fileName))
    {
    }

    /**
     * @brief Processes a section of the input file
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     * @param filePointer File stream pointing to the input file
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::process(
        const std::vector<std::string> &lineElements,
        size_t                         &lineNumber,
        std::fstream                   &filePointer
    )
    {
        _processHeader(lineElements, lineNumber);

        if (_isHeaderOnly())
            return;

        std::string line;
        auto        endedNormal = false;

        while (getline(filePointer, line))
        {
            line                = utilities::removeComments(line, "#");
            const auto elements = utilities::splitString(line);

            if (elements.empty())
            {
                ++lineNumber;
                continue;
            }

            if (utilities::toLowerCopy(elements[0]) == "end")
            {
                ++lineNumber;
                endedNormal = true;
                break;
            }

            _processSection(elements, lineNumber);

            ++lineNumber;
        }

        for (const auto &pendingLine : _pendingLines)
            _processPendingSection(pendingLine.first, pendingLine.second);

        _endedNormally(endedNormal);
    }

    /**
     * @brief Default implementation for processing a section
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     *
     * @throws exc::InternalException if the section is not header only
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_processSection(
        const std::vector<std::string> & /*lineElements*/,
        size_t /*lineNumber*/
    )
    {
        if (!_isHeaderOnly())
        {
            throw exc::InternalException(
                "Section " + getTitle() + " encountered in file " + _fileName +
                ", but it is not a header only section!"
            );
        }
    }

    /**
     * @brief Default implementation for processing a pending section
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     *
     * @throws exc::InternalException if the section is not header only
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_processPendingSection(
        const LineElements & /*lineElements*/,
        size_t /*lineNumber*/
    ) const
    {
    }

    /**
     * @brief Adds a pending line to be processed later
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_addPendingLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        _pendingLines.emplace_back(lineElements, lineNumber);
    }

    /**
     * @brief Throws a critical exception if the section did not end normally
     *
     * @param endedNormally Indicates whether the section ended normally
     *
     * @throws exc::CriticalException<Exception> if the section ended abnormally
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_endedNormally(bool endedNormally) const
    {
        if (!endedNormally)
        {
            throw exc::CriticalException<Exception>(
                "Section " + getTitle() + " section ended abnormally in file " +
                _fileName + "!"
            );
        }
    }

    /**
     * @brief Processes the header of the section
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     *
     * @throws exc::CriticalException<Exception> if the expected section is not
     * found
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (_isHeaderOnly())
        {
            throw exc::InternalException(
                "Header only section " + getTitle() + " encountered in file " +
                _fileName + "!"
            );
        }

        if (lineElements.empty() ||
            utilities::toLowerAndReplaceDashesCopy(lineElements[0]) !=
                getTitle())
        {
            throw exc::CriticalException<Exception>(
                "Expected section " + getTitle() + " not found at line " +
                std::to_string(lineNumber) + " in file " + _fileName + "!"
            );
        }
    }

    /**
     * @brief Indicates whether the section is header only
     *
     * @return true if the section is header only, false otherwise
     */
    template <ExceptionType Exception>
    bool BeginEndSection<Exception>::_isHeaderOnly() const
    {
        return false;
    }

    template class BeginEndSection<ExceptionType::ParameterFileError>;
    template class BeginEndSection<ExceptionType::TopologyError>;
    template class BeginEndSection<ExceptionType::InternalError>;
    template class BeginEndSection<ExceptionType::CVFileError>;

}   // namespace input
