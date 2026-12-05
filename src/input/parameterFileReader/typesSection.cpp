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

#include "typesSection.hpp"

#include <format>
#include <utility>

#include "exceptions.hpp"
#include "potentialSettings.hpp"

namespace input::parameterFile
{
    /**
     * @brief Constructs a TypesSection with the given PotentialSettings
     * reference
     *
     * @param potentialSettings Reference to the PotentialSettings object
     */
    TypesSection::TypesSection(
        std::string        fileName,
        PotentialSettings &potentialSettings
    )
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _potentialSettings(mstd::Ref<PotentialSettings>(potentialSettings))
    {
    }

    /**
     * @brief returns the keyword of the section
     *
     * @return std::string
     */
    std::string TypesSection::getTitle() const { return "types"; }

    /**
     * @brief process types section and sets the scale factors for the 1-4
     * interactions in potentialSettings
     *
     * @details The types section is used to set the scale factors for the 1-4
     * interactions. The line must have the following form for backward
     * compatibility: 1) dummy 2) dummy 3) dummy 4) dummy 5) dummy 6) dummy 7)
     * scaleCoulomb 8) scaleVanDerWaals
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * to store processed parameter file data
     * @param fileName the name of the parameter file being processed
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 8
     * @throw exc::ParameterFileException if scaleCoulomb is not between
     * 0 and 1
     * @throw exc::ParameterFileException if scaleVanDerWaals is not
     * between 0 and 1
     */
    void TypesSection::_processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 8)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file \"{}\" types "
                    "section at line {} - number of elements has to be 8!",
                    _get_fileName(),
                    lineNumber
                )
            );
        }

        const auto scaleCoulomb     = stod(lineElements[6]);
        const auto scaleVanDerWaals = stod(lineElements[7]);
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        if (scaleCoulomb < 0.0 || scaleCoulomb > 1)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong scaleCoulomb in parameter file \"{}\" types section "
                    "at line {} - has to be between 0 and 1!",
                    _get_fileName(),
                    lineNumber
                )
            );
        }

        if (scaleVanDerWaals < 0.0 || scaleVanDerWaals > 1)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong scaleVanDerWaals in parameter file \"{}\" types "
                    "section at line {} - has to be between 0 and 1!",
                    _get_fileName(),
                    lineNumber
                )
            );
        }

        _potentialSettings->set_scale14CoulombByUser(scaleCoulomb);
        _potentialSettings->set_scale14VDWByUser(scaleVanDerWaals);
    }

    /**
     * @brief Indicates whether the section is header only
     *
     * @return true if the section is header only, false otherwise
     */
    bool TypesSection::_isHeaderOnly() const { return true; }

}   // namespace input::parameterFile
