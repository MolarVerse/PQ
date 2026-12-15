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

#include "moldescriptorReader.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "logOutput.hpp"
#include "moleculeType.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace input::molDescriptor
{

    /**
     * @brief constructor
     *
     * @details opens moldescritor file pointer
     *
     * @param fileName the name of the moldescriptor file to read
     *
     * @throw InputFileException if file not found
     */
    MoldescriptorReader::MoldescriptorReader(std::string fileName)
        : _fileName(std::move(fileName))
    {
        _fp.open(_fileName);
    }

    /**
     * @brief wrapper to construct MoldescriptorReader and read moldescriptor
     * file
     *
     */
    void readMolDescriptor(
        molsys::SimulationBox &simulationBox,
        const Settings        &settings,
        out::LogOutput        &logOutput
    )
    {
        const auto fileName = settings.fileSettings.get_molDescriptorFile();

        out::StdoutOutput::writeRead("Moldescriptor File", fileName);
        logOutput.writeRead("Moldescriptor File", fileName);

        MoldescriptorReader reader(fileName);
        reader.read(
            simulationBox,
            settings.forceFieldSettings.isNonCoulombicActive()
        );
    }

    /**
     * @brief read moldescriptor file
     *
     * @details Processes each line of the moldescriptor file. If a molecule is
     * found the molecule is processed in a separate function. Following
     * keywords are recognized:
     * - water_type "<int>" - sets the water type
     * - ammonia_type "<int>" - sets the ammonia type
     * - "<molecule_name> <number_of_atoms> <charge>" - defines a molecule
     *
     * @throws MolDescriptorException if there is an error in the
     * moldescriptor file
     */
    void MoldescriptorReader::read(
        molsys::SimulationBox &simulationBox,
        bool                   isNonCoulombicActive
    )
    {
        std::string line;

        _lineNumber = 0;

        while (getline(_fp, line))
        {
            line              = utilities::removeComments(line, "#");
            auto lineElements = utilities::splitString(line);

            ++_lineNumber;

            if (lineElements.empty())
                continue;

            if (lineElements.size() > 1)
            {
                const auto molStr =
                    utilities::toLowerAndReplaceDashesCopy(lineElements[0]);

                if ("water_type" == molStr)
                {
                    simulationBox.set_waterType(
                        MolType{utilities::stringToULL(lineElements[1])}
                    );
                }
                else if ("ammonia_type" == molStr)
                {
                    simulationBox.set_ammoniaType(
                        MolType{utilities::stringToULL(lineElements[1])}
                    );
                }
                else
                {
                    processMolecule(
                        lineElements,
                        simulationBox,
                        isNonCoulombicActive
                    );
                }
            }
            else
            {
                throw exc::MolDescriptorException(
                    std::format(
                        "Error in moldescriptor file at line {}",
                        _lineNumber
                    )
                );
            }
        }

        _checkQMReferenceEnergies(simulationBox.get_moleculeTypes());
    }

    /**
     * @brief checks that either no moltype or every moltype has a QM
     * reference energy
     *
     * @throws MolDescriptorException if only some moltypes have one
     */
    void MoldescriptorReader::_checkQMReferenceEnergies(
        const std::vector<molsys::MoleculeType> &moleculeTypes
    )
    {
        const auto hasReference = [](const auto &moleculeType)
        { return moleculeType.hasQMReferenceEnergy(); };

        if (std::ranges::none_of(moleculeTypes, hasReference))
        {
            return;
        }

        const auto missing =
            std::ranges::find_if_not(moleculeTypes, hasReference);

        if (missing != moleculeTypes.end())
        {
            throw exc::MolDescriptorException(
                std::format(
                    "Moltype {} has no qm_reference_energy line - once one "
                    "moltype has a QM reference energy, every moltype needs "
                    "one",
                    missing->get_name()
                )
            );
        }
    }

    /**
     * @brief process molecule in moldescriptor file
     *
     * @details Processes the header line of a molecule and then reads the atom
     * lines. The header line has to have following format:
     * `<molecule_name> <number_of_atoms> <charge>` - defines a molecule.
     * The atom lines have to have following format:
     * `<atom_name> <external_atom_type> <partial_charge> [<external_vdw_type>]`
     * (external_vdw_type optional if noncoulombics is not activated) After
     * processing the atom lines the external atom types are converted to
     * internal atom types
     *
     * @param lineElements the elements of the current line in the moldescriptor
     * file, split by whitespace
     * @param simulationBox the simulation box to which the molecule belongs
     * @param isNonCoulombicActive indicates whether noncoulombic interactions
     * are active
     *
     * @throws MolDescriptorException if number of arguments of
     * header line is less than 3
     * @throws MolDescriptorException if eof is reached before all
     * atoms of a molecule are read
     * @throws MolDescriptorException if number of arguments of
     * atom line is not 3 or 4
     * @throws MolDescriptorException if noncoulombics is activated
     * but no global van der Waals parameter
     */
    void MoldescriptorReader::processMolecule(
        std::vector<std::string> &lineElements,
        molsys::SimulationBox    &simulationBox,
        bool                      isNonCoulombicActive
    )
    {
        if (lineElements.size() < 3)
        {
            throw exc::MolDescriptorException(
                std::format(
                    "Not enough arguments in moldescriptor file at line {}",
                    _lineNumber
                )
            );
        }

        molsys::MoleculeType molecule(lineElements[0]);

        molecule.setNumberOfAtoms(stoul(lineElements[1]));

        try
        {
            molecule.set_charge(stoi(lineElements[2]));
        }
        catch (const std::invalid_argument &)
        {
            throw exc::MolDescriptorException(format(
                "Invalid molecular charge \"{}\" at line \"{}\".\n",
                lineElements[2],
                _lineNumber
            ));
        }
        catch (const std::out_of_range &)
        {
            throw exc::MolDescriptorException(format(
                "Invalid molecular charge \"{}\" at line \"{}\".\n",
                lineElements[2],
                _lineNumber
            ));
        }

        molecule.set_moltype(
            MolType{simulationBox.get_moleculeTypes().size() + 1}
        );

        std::string line;
        size_t      atomCount = 0;

        while (atomCount < molecule.getNumberOfAtoms())
        {
            if (_fp.eof())
            {
                throw exc::MolDescriptorException(
                    "Error reading of moldescriptor stopped before last "
                    "molecule "
                    "was finished"
                );
            }

            getline(_fp, line);
            line         = utilities::removeComments(line, "#");
            lineElements = utilities::splitString(line);

            ++_lineNumber;

            if (lineElements.empty())
                continue;

            if ("qm_reference_energy" ==
                utilities::toLowerAndReplaceDashesCopy(lineElements[0]))
            {
                _processQMReferenceEnergy(lineElements, molecule);
                continue;
            }

            if ((3 == lineElements.size()) || (4 == lineElements.size()))
            {
                molecule.add_atomNames(lineElements[0]);
                molecule.add_externalAtomTypes(
                    ExtAtomType{stoul(lineElements[1])}
                );
                molecule.add_partialCharges(
                    stod(lineElements[2]) * elementary_charge
                );

                ++atomCount;
            }

            else
            {
                throw exc::MolDescriptorException(
                    std::format(
                        "Atom line in moldescriptor file at line {} has to "
                        "have 3 "
                        "or 4 "
                        "elements",
                        _lineNumber
                    )
                );
            }

            if (isNonCoulombicActive)
            {
                if (lineElements.size() != 4)
                {
                    throw exc::MolDescriptorException(
                        std::format(
                            "Error in moldescriptor file at line {} - force "
                            "field "
                            "noncoulombics is "
                            "activated but no global van der Waals parameter "
                            "given",
                            _lineNumber
                        )
                    );
                }

                const auto vdwType = ExtVdwType{stoul(lineElements[3])};
                molecule.add_externalGlobalVDWTypes(vdwType);
            }
        }

        _convertExternalToInternalAtomTypes(molecule);

        simulationBox.add_moleculeTypes(molecule);
    }

    /**
     * @brief process the optional QM reference energy line of a molecule
     *
     * @details format: `qm_reference_energy <energy>` in kcal/mol
     *
     * @param lineElements
     * @param molecule
     *
     * @throws MolDescriptorException if the line has not exactly 2 elements
     * or the energy is not a number
     */
    void MoldescriptorReader::_processQMReferenceEnergy(
        const std::vector<std::string> &lineElements,
        molsys::MoleculeType           &molecule
    ) const
    {
        auto isValid = lineElements.size() == 2;
        auto energy  = 0.0;

        if (isValid)
        {
            const auto &value  = lineElements[1];
            const auto *end    = std::to_address(value.end());
            const auto  result = std::from_chars(value.data(), end, energy);
            isValid            = result.ec == std::errc{} && result.ptr == end;
        }

        if (!isValid)
        {
            throw exc::MolDescriptorException(
                std::format(
                    "Invalid QM reference energy line in moldescriptor file at "
                    "line {} - expected \"qm_reference_energy <energy>\"",
                    _lineNumber
                )
            );
        }

        molecule.setQMReferenceEnergy(energy * kcal_per_mol);
    }

    /**
     * @brief convert external to internal atom types
     *
     * @details In order to manage if user declares for example only atom type 1
     * and 3 in the moldescriptor file, the internal atom types are the 0 and 1.
     *
     * @param molecule
     */
    void MoldescriptorReader::_convertExternalToInternalAtomTypes(
        molsys::MoleculeType &molecule
    )
    {
        const size_t numberOfAtoms = molecule.getNumberOfAtoms();

        for (MolecularAtomIndex i{0}; i.get() < numberOfAtoms; ++i)
        {
            const auto externalAtomType = molecule.get_externalAtomTypes(i);
            molecule.addExternalToInternalAtomTypeElement(
                externalAtomType,
                AtomType{i.get()}
            );
        }

        for (MolecularAtomIndex i{0}; i.get() < numberOfAtoms; ++i)
        {
            const auto externalAtomType = molecule.get_externalAtomTypes(i);
            molecule.add_atomTypes(
                molecule.getInternalAtomType(externalAtomType)
            );
        }
    }

}   // namespace input::molDescriptor
