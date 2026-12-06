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

#include "dihedralSection.hpp"

#include <format>

#include "dihedralType.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "units/units.hpp"

namespace input::parameterFile
{
    /**
     * @brief constructs a DihedralSection with the given force field
     *
     * @param fileName Name of the parameter file being processed
     * @param forceField pointer to the force field to which dihedral types will
     * be added
     */
    DihedralSection::DihedralSection(
        std::string     fileName,
        ff::ForceField &forceField
    )
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _forceField(forceField)
    {
    }

    /**
     * @brief returns the keyword of the dihedral section
     *
     * @return "dihedrals"
     */
    std::string DihedralSection::getTitle() const { return _title; }

    /**
     * @brief returns the keyword of the dihedral section (static version)
     *
     * @return "dihedrals"
     */
    std::string DihedralSection::getTitleStatic() { return _title; }

    /**
     * @brief processes one line of the dihedral section of the parameter file
     * and adds the dihedral type to the force field
     *
     * @details The line is expected to have the following format:
     * 1. dihedralTypeId
     * 2. forceConstant
     * 3. periodicity
     * 4. phaseShift
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 4
     * @throw exc::ParameterFileException if periodicity is negative
     */
    void DihedralSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.size() != 4)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file dihedral "
                    "section at line {} - number of elements has to be 4!",
                    lineNumber
                )
            );
        }

        auto id            = DihedralId{stoul(lineElements[0])};
        auto forceConstant = stod(lineElements[1]) * kcal_per_mol;
        auto periodicity   = stod(lineElements[2]);
        auto phase         = stod(lineElements[3]) * deg;

        if (periodicity < 0.0)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Parameter file dihedral section at line {} - periodicity "
                    "has to be positive!",
                    lineNumber
                )
            );
        }

        auto dihedralType = ff::DihedralType(
            id,
            DihedralParams{
                .forceConstant = forceConstant,
                .frequency     = periodicity,
                .phaseShift    = phase
            }
        );

        _forceField->addDihedralType(dihedralType);
    }

}   // namespace input::parameterFile
