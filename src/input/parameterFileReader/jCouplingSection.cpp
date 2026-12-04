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

#include "jCouplingSection.hpp"

#include <format>

#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "jCouplingType.hpp"
#include "units.hpp"

namespace input::parameterFile
{
    /**
     * @brief constructs a JCouplingSection object
     *
     * @param fileName the name of the parameter file
     * @param forceField reference to the ForceFieldClass object
     */
    JCouplingSection::JCouplingSection(
        std::string     fileName,
        ff::ForceField &forceField
    )
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _forceField(forceField)
    {
    }

    /**
     * @brief returns the keyword of the j-coupling section
     *
     * @return "j-couplings"
     */
    std::string JCouplingSection::getTitle() const { return _title; }

    /**
     * @brief returns the keyword of the j-coupling section (static version)
     *
     * @return "j_couplings"
     */
    std::string JCouplingSection::getTitleStatic() { return _title; }

    /**
     * @brief processes one line of the j-coupling section of the parameter file
     * and adds the j-coupling type to the force field
     *
     * @details The line is expected to have the following format:
     * 1. jCouplingTypeId
     * 2. J0
     * 3. forceConstant
     * 4. a
     * 5. b
     * 6. c
     * 7. phaseShift
     * 8. symmetry +/-/0 or anything
     *
     * According to the following equation:
     *
     * J = a * cos(phi + phaseShift)^2 + b * cos(phi + phaseShift) + c
     *
     * where phi is the dihedral angle
     *
     * V_J = forceConstant * (J - J_0)^2
     *
     * The symmetry parameter is used to determine the symmetry of the
     * j-coupling
     *     - if symmetry is 0, no j-coupling is calculated
     *     - if symmetry is +, the j-coupling is calculated if J > J_0
     *     - if symmetry is -, the j-coupling is calculated if J < J_0
     *     - if symmetry is anything else, the j-coupling is calculated if J !=
     * J_0
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * @throw ParameterFileException if number of elements in line
     * is not 7 or 8
     */
    void JCouplingSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 7 && lineElements.size() != 8)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file j-coupling "
                    "section at "
                    "line {} - number of elements has to be 7 or 8!",
                    lineNumber
                )
            );
        }

        auto id            = stoul(lineElements[0]);
        auto J0            = stod(lineElements[1]);
        auto forceConstant = stod(lineElements[2]);
        auto constA        = stod(lineElements[3]);
        auto constB        = stod(lineElements[4]);
        auto constC        = stod(lineElements[5]);
        auto phase         = stod(lineElements[6]) * deg;

        auto upperSymmetry = true;
        auto lowerSymmetry = true;

        if (lineElements.size() == 8)
        {
            const auto &symmetry = lineElements[7];

            if (symmetry == "0")
                upperSymmetry = lowerSymmetry = false;

            if (symmetry == "+")
                lowerSymmetry = false;

            if (symmetry == "-")
                upperSymmetry = false;
        }
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        auto jCouplingType = ff::JCouplingType(
            id,
            JCouplingParams{
                .J0            = J0,
                .forceConstant = forceConstant,
                .a             = constA,
                .b             = constB,
                .c             = constC,
                .phaseShift    = phase
            }
        );

        jCouplingType.setUpperSymmetry(upperSymmetry);
        jCouplingType.setLowerSymmetry(lowerSymmetry);

        _forceField->addJCouplingType(jCouplingType);
    }

}   // namespace input::parameterFile
