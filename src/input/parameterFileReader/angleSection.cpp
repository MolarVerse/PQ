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

#include "angleSection.hpp"

#include <format>

#include "angleType.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "units.hpp"

namespace input::parameterFile
{

    /**
     * @brief constructs an AngleSection object with the given force field
     *
     * @param fileName Name of the parameter file being processed
     * @param forceField Reference to the force field object where angle types
     * will be added
     */
    AngleSection::AngleSection(std::string fileName, ff::ForceField &forceField)
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _forceField(forceField)
    {
    }

    /**
     * @brief returns the keyword of the angle section
     *
     * @return "angles"
     */
    std::string AngleSection::getTitle() const { return _title; }

    /**
     * @brief returns the keyword of the angle section (static version)
     *
     * @return "angles"
     */
    std::string AngleSection::getTitleStatic() { return _title; }

    /**
     * @brief processes one line of the angle section of the parameter file and
     * adds the angle type to the force field
     *
     * @details The line is expected to have the following format:
     * 1. angleTypeId
     * 2. equilibriumAngle
     * 3. forceConstant
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 3
     */
    void AngleSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.size() != 3)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file angle section "
                    "at "
                    "line "
                    "{} - number of elements has to be 3!",
                    lineNumber
                )
            );
        }

        auto id               = AngleId{stoul(lineElements[0])};
        auto equilibriumAngle = stod(lineElements[1]);
        auto forceConstant    = stod(lineElements[2]);

        auto angleType = ff::AngleType(
            id,
            AngleParams{
                .equilibrium   = equilibriumAngle * deg,
                .forceConstant = forceConstant * kcal_per_mol / rad / rad
            }
        );

        _forceField->addAngleType(angleType);
    }

}   // namespace input::parameterFile
