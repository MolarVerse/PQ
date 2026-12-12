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

#include "intraNonBondedReader.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <optional>
#include <ranges>
#include <string_view>
#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "generalSettings.hpp"
#include "intraNonBonded.hpp"
#include "intraNonBondedContainer.hpp"
#include "logOutput.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stringUtilities.hpp"

namespace input::intraNonBondedReader
{

    /**
     * @brief construct IntraNonBondedReader object and read the file
     *
     * @param settings the settings, which say whether the file is needed and
     * where it is
     * @param simulationBox the simulation box the intra non bonded interactions
     * belong to
     * @param intraNonBonded the intra non bonded interactions that are filled
     * @param logOutput the log output the reading is reported to
     */
    void readIntraNonBondedFile(
        const Settings                 &settings,
        const molsys::SimulationBox    &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        out::LogOutput                 &logOutput
    )
    {
        if (!settings.generalSettings.isIntraNonBondedActivated())
            return;

        const auto &fileSettings = settings.fileSettings;

        if (!fileSettings.isIntraNonBondedFileNameSetByUser())
            throw exc::IntraNonBondedException(
                "Intra non bonded file not provided by the user"
            );

        const auto fileName = fileSettings.get_intraNonBondedFile();

        out::StdoutOutput::writeRead("Intra Non-Bonded File", fileName);
        logOutput.writeRead("Intra Non-Bonded File", fileName);

        IntraNonBondedReader reader(fileName);
        reader.read(simulationBox, intraNonBonded);
    }

    /**
     * @brief Construct a new Intra Non Bonded Reader:: Intra Non Bonded Reader
     * object
     *
     * @param fileName
     */
    IntraNonBondedReader::IntraNonBondedReader(const std::string &fileName)
        : _fileName(fileName), _fp(fileName)
    {
    }

    /**
     * @brief reads the intra non bonded interactions from the intraNonBonded
     * file
     *
     * @details The function reads the intra non bonded interactions from the
     * intraNonBonded file. It calls the processMolecule function if a molecule
     * type is found. The molecule type can be given either via the string name
     * or the size_t molecule type.
     *
     * @throws exc::IntraNonBondedException if the intraNonBonded file
     * is not provided by the user
     * @throws exc::IntraNonBondedException if the intraNonBonded file
     * does not exist
     * @throws exc::IntraNonBondedException if the molecule type is not
     * found
     */
    void IntraNonBondedReader::read(
        const molsys::SimulationBox    &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded
    )
    {
        std::string line;

        while (getline(_fp, line))
        {
            line              = utilities::removeComments(line, "#");
            auto lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++_lineNumber;
                continue;
            }

            const auto moleculeType =
                findMoleculeType(lineElements[0], simulationBox);

            processMolecule(moleculeType, simulationBox, intraNonBonded);

            ++_lineNumber;
        }

        checkDuplicates(intraNonBonded);
    }

    /**
     * @brief finds the molecule type either by string
     *
     * @param id the name of the molecule type
     * @param simulationBox the simulation box that knows the molecule types
     * @return MolType
     *
     * @throws exc::IntraNonBondedException if the molecule type is not
     * found
     */
    MolType IntraNonBondedReader::findMoleculeType(
        const std::string           &id,
        const molsys::SimulationBox &simulationBox
    ) const
    {
        auto molTypeFromString = simulationBox.findMoleculeTypeByString(id);

        if (molTypeFromString.has_value())
            return molTypeFromString.value();

        MolType molTypeFromSizeT{};

        try
        {
            molTypeFromSizeT = MolType{stoul(id)};
        }
        catch (...)
        {
            throw exc::IntraNonBondedException(format(
                "ERROR: could not find molecule type '{}' in line {} in file "
                "'{}'",
                id,
                _lineNumber,
                _fileName
            ));
        }

        const bool molTypeExists =
            simulationBox.moleculeTypeExists(molTypeFromSizeT);

        if (molTypeExists)
            return molTypeFromSizeT;

        throw exc::IntraNonBondedException(format(
            "ERROR: could not find molecule type '{}' in line {} in file "
            "'{}'",
            id,
            _lineNumber,
            _fileName
        ));
    }

    /**
     * @brief processes the intra nonBonded interactions for a given molecule
     * type
     *
     * @details for each reference atom the partner atoms are stored with
     * their 0-based index and a separate 1-4 flag. A negative atom index in
     * the file marks a 1-4 interaction that has to be scaled accordingly.
     *
     * Each line should have the following format:
     * `<reference atom index> <atom index 1> <atom index 2> ...`
     * (negative atom index means 1-4 interaction)
     *
     * The molecule section should end with "END" (case insensitive)
     *
     * @param moleculeType the molecule type of the section
     * @param simulationBox the simulation box that knows the molecule types
     * @param intraNonBonded the intra non bonded interactions that are filled
     *
     * @throws exc::IntraNonBondedException if the reference atom index
     * is out of range
     * @throws exc::IntraNonBondedException if the abs(atom index) is
     * out of range
     * @throws exc::IntraNonBondedException if "END" is not found
     */
    void IntraNonBondedReader::processMolecule(
        MolType                         moleculeType,
        const molsys::SimulationBox    &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded
    )
    {
        std::string line;
        auto        endedNormal = false;

        const auto &molType = simulationBox.findMoleculeType(moleculeType);

        const auto nAtoms = molType.getNumberOfAtoms();

        std::vector<intraNonBonded::IntraNonBondedPartners> partners(nAtoms);

        ++_lineNumber;

        while (getline(_fp, line))
        {
            line                    = utilities::removeComments(line, "#");
            const auto lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++_lineNumber;
                continue;
            }

            if (utilities::toLowerCopy(lineElements[0]) == "end")
            {
                endedNormal = true;
                break;
            }

            const auto refAtomIdx =
                static_cast<size_t>(stoi(lineElements[0]) - 1);

            if (refAtomIdx >= nAtoms)
            {
                throw exc::IntraNonBondedException(format(
                    "ERROR: reference atom index '{}' in line {} in file '{}' "
                    "is "
                    "out of range",
                    lineElements[0],
                    _lineNumber,
                    _fileName
                ));
            }

            auto addPartnerToRefAtom =
                [&partners, refAtomIdx, nAtoms, this](const auto &lineElement)
            {
                const auto atomNumber    = stoi(lineElement);
                const auto absAtomNumber = std::abs(atomNumber);

                if (absAtomNumber == 0 ||
                    absAtomNumber > static_cast<int>(nAtoms))
                {
                    throw exc::IntraNonBondedException(format(
                        "ERROR: atom index '{}' in line {} in file '{}' is out "
                        "of range",
                        lineElement,
                        _lineNumber,
                        _fileName
                    ));
                }

                partners[refAtomIdx].push_back({
                    .atomIndex  = MolecularAtomIndex{static_cast<size_t>(
                        absAtomNumber - 1
                    )},
                    .isScaled14 = atomNumber < 0,
                });
            };

            std::ranges::for_each(
                lineElements | std::views::drop(1),
                addPartnerToRefAtom
            );

            ++_lineNumber;
        }

        if (!endedNormal)
        {
            throw exc::IntraNonBondedException(format(
                "ERROR: could not find 'END' for moltype '{}' in file '{}'",
                moleculeType.toString(),
                _fileName
            ));
        }

        const auto container =
            intraNonBonded::IntraNonBondedContainer(moleculeType, partners);

        intraNonBonded.addIntraNonBondedContainer(container);
    }

    /**
     * @brief checks if a molecule type is defined multiple times
     *
     * @throws exc::IntraNonBondedException if a molecule type is
     * defined multiple times
     *
     */
    void IntraNonBondedReader::checkDuplicates(
        const intraNonBonded::IntraNonBonded &intraNonBonded
    ) const
    {
        const auto nonBondedCont = intraNonBonded.getIntraNonBondedContainers();

        auto transform = [](const auto &container)
        { return container.getMolType(); };

        auto moleculeTypesView =
            nonBondedCont | std::views::transform(transform);

        const auto start = moleculeTypesView.begin();
        const auto end   = moleculeTypesView.end();

        std::vector<MolType> moleculeTypes(start, end);
        std::ranges::sort(moleculeTypes);
        const auto it = std::ranges::adjacent_find(moleculeTypes);

        if (it != moleculeTypes.end())
        {
            throw exc::IntraNonBondedException(format(
                "ERROR: moltype '{}' is defined multiple times in file '{}'",
                it->toString(),
                _fileName
            ));
        }
    }

    /**
     * @brief sets the file name
     *
     * @param fileName
     */
    void IntraNonBondedReader::setFileName(const std::string_view &fileName)
    {
        _fileName = fileName;
    }

    /**
     * @brief reinitializes the file pointer
     */
    void IntraNonBondedReader::reInitializeFp()
    {
        _fp = std::ifstream(_fileName);
    }

}   // namespace input::intraNonBondedReader
