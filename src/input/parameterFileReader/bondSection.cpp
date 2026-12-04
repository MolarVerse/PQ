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

#include "bondSection.hpp"

#include <format>
#include <utility>

#include "bondType.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "units.hpp"

namespace input::parameterFile
{
    /**
     * @brief constructs a BondSection object with the given force field
     *
     * @param forceField Reference to the force field object where bond types
     * will be added
     */
    BondSection::BondSection(std::string fileName, ff::ForceField &forceField)
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _forceField(forceField)
    {
    }

    /**
     * @brief returns the keyword of the bond section
     *
     * @return "bonds"
     */
    std::string BondSection::getTitle() const { return _title; }

    /**
     * @brief returns the keyword of the bond section (static version)
     *
     * @return "bonds"
     */
    std::string BondSection::getTitleStatic() { return _title; }

    /**
     * @brief processes one line of the bond section of the parameter file and
     * adds the bond type to the force field
     *
     * @details The line is expected to have the following format:
     * 1. bondTypeId
     * 2. equilibriumDistance
     * 3. forceConstant
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * is not 3
     * @throw exc::ParameterFileException if equilibrium distance is
     * negative
     */
    void BondSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.size() != 3)
        {
            throw exc::ParameterFileException(

                std::format(
                    "Wrong number of arguments in parameter file bond section "
                    "at line {} - number of elements has to be 3!",
                    lineNumber
                )

            );
        }

        auto id                  = BondId{stoul(lineElements[0])};
        auto equilibriumDistance = stod(lineElements[1]) * angstrom;
        auto forceConstant =
            stod(lineElements[2]) * kcal_per_mol / angstrom / angstrom;

        if (equilibriumDistance < 0.0)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Parameter file bond section at line {} - equilibrium "
                    "distance has to be positive!",
                    lineNumber
                )
            );
        }

        auto bondType = ff::BondType(
            id,
            BondParams{
                .equilibrium   = equilibriumDistance,
                .forceConstant = forceConstant
            }
        );

        _forceField->addBondType(bondType);
    }

}   // namespace input::parameterFile
