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

#include "parameterFileReader.hpp"

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "dihedralSection.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "improperDihedralSection.hpp"
#include "input/common/beginEndReader.hpp"
#include "jCouplingSection.hpp"
#include "logOutput.hpp"
#include "nonCoulombicsSection.hpp"
#include "settings.hpp"
#include "stdoutOutput.hpp"
#include "typesSection.hpp"

namespace input::parameterFile
{

    /**
     * @brief constructor
     *
     * @details initializes file pointer _fp with fileName and adds all
     * parameter file sections to _parameterFileSections
     *
     * @param filename Name of the parameter file
     * @param potentialSettings Settings that the types section writes to
     * @param forceFieldNonCoulomb Non Coulomb potential that the non coulombics
     * section fills; if it is a null pointer the section is only accepted and
     * not read
     * @param forceField Force field that the bond, angle, dihedral, improper
     * dihedral and J coupling sections fill; if it is a null pointer these
     * sections are only accepted and not read
     */
    ParameterFileReader::ParameterFileReader(
        const std::string         &filename,
        PotentialSettings         &potentialSettings,
        pot::ForceFieldNonCoulomb *forceFieldNonCoulomb,
        ff::ForceField            *forceField
    )
        : BeginEndReader<ExceptionType::ParameterFileError>(filename)
    {
        _addSection(
            std::make_unique<TypesSection>(filename, potentialSettings)
        );
        if (forceField != nullptr)
        {
            _addSection(std::make_unique<BondSection>(filename, *forceField));
            _addSection(std::make_unique<AngleSection>(filename, *forceField));
            _addSection(
                std::make_unique<DihedralSection>(filename, *forceField)
            );
            _addSection(
                std::make_unique<ImproperDihedralSection>(filename, *forceField)
            );
            _addSection(
                std::make_unique<JCouplingSection>(filename, *forceField)
            );
        }
        else
        {
            _addPossibleSectionName(BondSection::getTitleStatic());
            _addPossibleSectionName(AngleSection::getTitleStatic());
            _addPossibleSectionName(DihedralSection::getTitleStatic());
            _addPossibleSectionName(ImproperDihedralSection::getTitleStatic());
            _addPossibleSectionName(JCouplingSection::getTitleStatic());
        }

        if (forceFieldNonCoulomb != nullptr)
        {
            _addSection(
                std::make_unique<NonCoulombicsSection>(
                    filename,
                    potentialSettings,
                    *forceFieldNonCoulomb
                )
            );
        }
        else
        {
            _addPossibleSectionName(NonCoulombicsSection::getTitleStatic());
        }
    }

    /**
     * @brief constructs a ParameterFileReader and reads parameter file
     *
     * @param settings Reference to the Settings object containing simulation
     * configuration
     * @param forceFieldNonCoulomb Non Coulomb potential that the file fills, a
     * null pointer if it is not needed
     * @param forceField Force field that the file fills, a null pointer if it
     * is not needed
     * @param logOutput Reference to the LogOutput object used for logging read
     * operations
     */
    void readParameterFile(
        Settings                  &settings,
        pot::ForceFieldNonCoulomb *forceFieldNonCoulomb,
        ff::ForceField            *forceField,
        out::LogOutput            &logOutput
    )
    {
        if (!settings.forceFieldSettings.isActive())
            return;

        if (!settings.fileSettings.isParameterFileNameSetByUser())
            throw exc::InputFileException(
                "Parameter file needed for requested simulation setup"
            );

        const auto fileName = settings.fileSettings.get_parameterFile();

        out::StdoutOutput::writeRead("Parameter File", fileName);
        logOutput.writeRead("Parameter File", fileName);

        ParameterFileReader parameterFileReader(
            fileName,
            settings.potentialSettings,
            forceFieldNonCoulomb,
            forceField
        );
        parameterFileReader.read();
    }

}   // namespace input::parameterFile
