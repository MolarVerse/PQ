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

#include "nonCoulombicsSection.hpp"

#include <format>
#include <memory>
#include <string>

#include "buckinghamPair.hpp"
#include "exceptions.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "lennardJonesPair.hpp"
#include "morsePair.hpp"
#include "potentialSettings.hpp"
#include "stringUtilities.hpp"
#include "strongTypes.hpp"
#include "units.hpp"

namespace input::parameterFile
{

    /**
     * @brief constructs a NonCoulombicsSection object
     *
     * @param fileName the name of the parameter file
     * @param potentialSettings reference to the PotentialSettings object
     * @param nonCoulomb reference to the ForceFieldNonCoulomb object
     */
    NonCoulombicsSection::NonCoulombicsSection(
        std::string                fileName,
        PotentialSettings         &potentialSettings,
        pot::ForceFieldNonCoulomb &nonCoulomb
    )
        : BeginEndSection<ExceptionType::ParameterFileError>(std::move(fileName)
          ),
          _potentialSettings(potentialSettings),
          _nonCoulombPotential(nonCoulomb)
    {
    }

    /**
     * @brief keyword for nonCoulombics section
     *
     * @return "noncoulombics"
     */
    std::string NonCoulombicsSection::getTitle() const { return _title; }

    /**
     * @brief keyword for nonCoulombics section (static version)
     *
     * @return "noncoulombics"
     */
    std::string NonCoulombicsSection::getTitleStatic() { return _title; }

    /**
     * @brief processes the nonCoulombics header of the parameter file
     *
     * @note type of forceField can be given as second argument
     *       default is lj (Lennard Jones) which overrides default of guff
     *
     * @param lineElements
     * @param lineNumber
     * @param processData
     *
     * @throw exc::ParameterFileException if type of nonCoulombic is not
     * lj, buckingham or morse
     */
    void NonCoulombicsSection::_processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        using enum NonCoulombType;

        if (lineElements.size() > 1)
        {
            const auto type = utilities::toLowerCopy(lineElements[1]);

            if (type == "lj")
                _potentialSettings->set_nonCoulombTypeByUser(LJ);

            else if (type == "buckingham")
            {
                _potentialSettings->set_nonCoulombTypeByUser(BUCKINGHAM);
            }
            else if (type == "morse")
            {
                _potentialSettings->set_nonCoulombTypeByUser(MORSE);
            }
            else
            {
                throw exc::ParameterFileException(
                    std::format(
                        "Invalid type of nonCoulombic in parameter file \"{}\" "
                        "nonCoulombic section at line {} - has to be lj, "
                        "buckingham or morse!",
                        _get_fileName(),
                        lineNumber
                    )
                );
            }
        }
        else
        {
            // default of guff gets overriden
            _potentialSettings->set_nonCoulombTypeByUser(LJ);
        }
    }

    /**
     * @brief determines which nonCoulombic type is processed
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * @throw exc::ParameterFileException if nonCoulombic type is not
     * lj, buckingham or morse
     */
    void NonCoulombicsSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        using enum NonCoulombType;

        switch (_potentialSettings->get_nonCoulombType())
        {
            case LJ: _processLJ(lineElements, lineNumber); break;
            case BUCKINGHAM:
                _processBuckingham(lineElements, lineNumber);
                break;
            case MORSE: _processMorse(lineElements, lineNumber); break;

            case LJ_9_12:
            case GUFF:
            case NONE:
                throw exc::ParameterFileException(
                    std::format(
                        "Wrong type of nonCoulombic in parameter file "
                        "nonCoulombic "
                        "section at line {}  - has to be lj, buckingham or "
                        "morse!",
                        lineNumber
                    )
                );
        }
    }

    /**
     * @brief processes the LJ nonCoulombics section of the parameter file and
     * adds the LJ pair to the nonCoulombic potential
     *
     * @details The line is expected to have the following format:
     * 1. global van der Waals type 1
     * 2. global van der Waals type 2
     * 3. c6
     * 4. c12
     * 5. cutoff (optional); if not given or -1, the global Coulomb radius
     * cutoff is used
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 4 or 5
     */
    void NonCoulombicsSection::_processLJ(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 4 && lineElements.size() != 5)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file in Lennard "
                    "Jones "
                    "nonCoulombics section at line {} - number of "
                    "elements has to be 4 or 5!",
                    lineNumber
                )
            );
        }

        const auto atomType1 = ExtVdwType{stoul(lineElements[0])};
        const auto atomType2 = ExtVdwType{stoul(lineElements[1])};
        const auto c6        = stod(lineElements[2]);
        const auto c12       = stod(lineElements[3]);

        auto cutoff = -1.0 * angstrom;

        if (lineElements.size() == 5)
            cutoff = stod(lineElements[4]) * angstrom;
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        const auto nonCoulombCutoff =
            _potentialSettings->get_nonCoulombRadiusCutoff();

        if (cutoff < 0.0)
            cutoff = nonCoulombCutoff;

        auto &pot       = _nonCoulombPotential.get();
        auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(pot);

        const auto params = LJParams{
            .c6  = c6 * kcal_per_mol * angstrom6,
            .c12 = c12 * kcal_per_mol * angstrom12
        };

        potential.addNonCoulombicPair(
            std::make_shared<pot::LennardJonesPair>(
                atomType1,
                atomType2,
                cutoff,
                params
            )
        );
    }

    /**
     * @brief processes the buckingham nonCoulombics section of the parameter
     * file and adds the buckingham pair to the nonCoulombic potential
     *
     * @details The line is expected to have the following format:
     * 1. global van der Waals type 1
     * 2. global van der Waals type 2
     * 3. a
     * 4. dRho
     * 5. c6
     * 6. cutoff (optional); if not given or -1, the global Coulomb radius
     * cutoff is used
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 5 or 6
     */
    void NonCoulombicsSection::_processBuckingham(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 5 && lineElements.size() != 6)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file in Buckingham "
                    "nonCoulombics section at line {} - number of "
                    "elements has to be 5 or 6!",
                    lineNumber
                )
            );
        }

        const auto atomType1 = ExtVdwType{stoul(lineElements[0])};
        const auto atomType2 = ExtVdwType{stoul(lineElements[1])};
        const auto scale     = stod(lineElements[2]);
        const auto dRho      = stod(lineElements[3]) / angstrom;
        const auto c6        = stod(lineElements[4]);

        auto cutoff = -1.0 * angstrom;
        if (6 == lineElements.size())
            cutoff = stod(lineElements[5]) * angstrom;
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        const auto nonCoulombCutoff =
            _potentialSettings->get_nonCoulombRadiusCutoff();

        if (cutoff < 0.0)
            cutoff = nonCoulombCutoff;

        auto      &pot       = _nonCoulombPotential.get();
        auto      &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(pot);
        const auto params    = BuckinghamParams{
               .scaling = scale * kcal_per_mol,
               .dRho    = dRho,
               .c6      = c6 * kcal_per_mol * angstrom6
        };

        potential.addNonCoulombicPair(
            std::make_shared<pot::BuckinghamPair>(
                atomType1,
                atomType2,
                cutoff,
                params
            )
        );
    }

    /**
     * @brief processes the morse nonCoulombics section of the parameter file
     * and adds the morse pair to the nonCoulombic potential
     *
     * @details The line is expected to have the following format:
     * 1. global van der Waals type 1
     * 2. global van der Waals type 2
     * 3. dissociationEnergy
     * 4. wellWidth
     * 5. equilibriumDistance
     * 6. cutoff (optional); if not given or -1, the global Coulomb radius
     * cutoff is used
     *
     * @param lineElements
     * @param lineNumber the line number in the parameter file being processed
     * @param processData Reference to the ParamterFileProcessData object used
     * to store processed parameter file data
     *
     * @throw exc::ParameterFileException if number of elements in line
     * is not 5 or 6
     */
    void NonCoulombicsSection::_processMorse(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 5 && lineElements.size() != 6)
        {
            throw exc::ParameterFileException(
                std::format(
                    "Wrong number of arguments in parameter file in Morse "
                    "nonCoulombics section at line {} - number of "
                    "elements has to be 5 or 6!",
                    lineNumber
                )
            );
        }

        const auto atomType1           = ExtVdwType{stoul(lineElements[0])};
        const auto atomType2           = ExtVdwType{stoul(lineElements[1])};
        const auto dissociationEnergy  = stod(lineElements[2]);
        const auto wellWidth           = stod(lineElements[3]) / angstrom;
        const auto equilibriumDistance = stod(lineElements[4]) * angstrom;

        auto cutoff = -1.0 * angstrom;
        if (6 == lineElements.size())
            cutoff = stod(lineElements[5]) * angstrom;
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        const auto nonCoulombCutoff =
            _potentialSettings->get_nonCoulombRadiusCutoff();

        if (cutoff < 0.0)
            cutoff = nonCoulombCutoff;

        auto &pot       = _nonCoulombPotential.get();
        auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(pot);

        const auto params = MorseParams{
            .dissociationEnergy  = dissociationEnergy * kcal_per_mol,
            .wellWidth           = wellWidth,
            .equilibriumDistance = equilibriumDistance
        };

        potential.addNonCoulombicPair(
            std::make_shared<pot::MorsePair>(
                atomType1,
                atomType2,
                cutoff,
                params
            )
        );
    }

}   // namespace input::parameterFile
