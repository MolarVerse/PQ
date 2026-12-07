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

#include "input/common/beginEndReader.hpp"

#include <fstream>

#include "exceptions.hpp"
#include "input/common/beginEndSection.hpp"
#include "output/stdoutOutput.hpp"
#include "stringUtilities.hpp"

namespace input
{
    /**
     * @brief Construct a new Begin End Reader object
     *
     * @param fileName the name of the parameter file to read
     */
    template <ExceptionType Exception>
    BeginEndReader<Exception>::BeginEndReader(std::string fileName)
        : _fileName(std::move(fileName))
    {
    }

    template <ExceptionType Exception>
    BeginEndReader<Exception>::~BeginEndReader() = default;

    /**
     * @brief determines which section of the parameter file the header line
     * belongs to
     *
     * @param lineElements
     * @return the section, or nullptr (after a setup warning) if the section
     * is valid for the file but cannot be used with the current configuration
     *
     * @throws exc::CriticalException if unknown or already parsed keyword
     */
    template <ExceptionType Exception>
    BeginEndSection<Exception> *BeginEndReader<Exception>::_determineSection(
        const std::vector<std::string> &lineElements
    )
    {
        const auto iterStart = _sections.begin();
        const auto iterEnd   = _sections.end();

        const auto foundTitle =
            utilities::toLowerAndReplaceDashesCopy(lineElements[0]);

        for (auto section = iterStart; section != iterEnd; ++section)
        {
            if ((*section)->getTitle() == foundTitle)
            {
                _parsedSectionNames.insert(foundTitle);
                return (*section).get();
            }
        }

        if (_parsedSectionNames.contains(foundTitle))
        {
            throw exc::CriticalException<Exception>(
                "Section with title \"" + lineElements[0] +
                "\" has already been parsed in file \"" + _fileName + "\""
            );
        }

        if (_possibleSectionNames.contains(foundTitle))
        {
            out::StdoutOutput::writeSetupWarning(
                "Section with title \"" + lineElements[0] +
                "\" is a valid Section for file \"" + _fileName +
                "\", but with the current configuration it cannot be used"
            );
            return nullptr;
        }

        throw exc::CriticalException<Exception>(
            "Unknown section \"" + lineElements[0] + "\" in file \"" +
            _fileName + "\""
        );
    }

    /**
     * @brief reads a file and processes its sections according to the defined
     * begin-end structure
     *
     * @details This function reads the file specified by _fileName line by
     * line. For each line, it removes comments and splits the line into
     * elements. It then determines the corresponding section based on the first
     * element and processes the line using that section. After processing, the
     * section is deleted from the internal _sections container.
     *
     * @throws exc::CriticalException if file was not provided
     * @throws exc::CriticalException if file does not exist
     */
    template <ExceptionType Exception>
    void BeginEndReader<Exception>::read()
    {
        std::string line;
        size_t      lineNumber = 1;

        std::fstream filePointer{_fileName};

        while (getline(filePointer, line))
        {
            line              = utilities::removeComments(line, "#");
            auto lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++lineNumber;
                continue;
            }

            auto *section = _determineSection(lineElements);
            ++lineNumber;

            if (section == nullptr)
            {
                // section is valid but not used: skip its body up to "end"
                while (getline(filePointer, line))
                {
                    ++lineNumber;
                    line                = utilities::removeComments(line, "#");
                    const auto elements = utilities::splitString(line);

                    if (!elements.empty() &&
                        utilities::toLowerCopy(elements[0]) == "end")
                    {
                        break;
                    }
                }
                continue;
            }

            section->process(lineElements, lineNumber, filePointer);

            _deleteSection(section);
        }
    }

    /**
     * @brief deletes section from _sections
     *
     * @param section pointer to the section to be deleted from _sections
     */
    template <ExceptionType Exception>
    void BeginEndReader<Exception>::_deleteSection(
        const BeginEndSection<Exception> *section
    )
    {
        auto sectionIsEqual = [section](auto &sectionUniquePtr)
        { return sectionUniquePtr.get() == section; };

        const auto result = std::ranges::find_if(_sections, sectionIsEqual);
        _sections.erase(result);
    }

    /**
     * @brief adds a new section to the internal _sections container
     *
     * @param section unique pointer to the section to be added
     */
    template <ExceptionType Exception>
    void BeginEndReader<Exception>::_addSection(
        std::unique_ptr<BeginEndSection<Exception>> section
    )
    {
        if (_possibleSectionNames.contains(section->getTitle()))
        {
            throw exc::InternalException(
                "Section with title " + section->getTitle() +
                " already exists when setting up reader for file " + _fileName +
                "!. This is definitely a developer error and should be fixed "
                "in the code."
            );
        }
        _possibleSectionNames.insert(section->getTitle());
        _sections.push_back(std::move(section));
    }

    /**
     * @brief adds a possible section name to the internal _possibleSectionNames
     * set
     *
     * @param sectionName the name of the possible section to be added
     */
    template <ExceptionType Exception>
    void BeginEndReader<Exception>::_addPossibleSectionName(
        const std::string &sectionName
    )
    {
        if (_possibleSectionNames.contains(sectionName))
        {
            throw exc::InternalException(
                "Possible section name " + sectionName +
                " already exists when setting up reader for file " + _fileName +
                "!. This is definitely a developer error and should be fixed "
                "in the code."
            );
        }

        _possibleSectionNames.insert(sectionName);
    }

    template class BeginEndReader<ExceptionType::ParameterFileError>;
    template class BeginEndReader<ExceptionType::TopologyError>;
    template class BeginEndReader<ExceptionType::InternalError>;
    template class BeginEndReader<ExceptionType::CVFileError>;

}   // namespace input
