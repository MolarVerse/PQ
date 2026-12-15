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

#include "guffDatReader.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <format>
#include <fstream>
#include <memory>
#include <ranges>
#include <tuple>
#include <utility>

#include "buckinghamPair.hpp"
#include "constants.hpp"
#include "defaults.hpp"
#include "enums/potential.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "guffNonCoulomb.hpp"
#include "guffPair.hpp"
#include "lennardJonesPair.hpp"
#include "logOutput.hpp"
#include "mathUtilities.hpp"
#include "molecule.hpp"
#include "morsePair.hpp"
#include "potentialSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stringUtilities.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "waterModelSettings.hpp"

namespace input::guffdat
{

    /**
     * @brief Construct a new Guff Dat Reader:: Guff Dat Reader object
     *
     * @details Following steps are performed:
     * 1. setupGuffMaps()
     * 2. read()
     * 3. postProcessSetup()
     *
     * @param settings the simulation settings containing file paths and other
     * configuration options
     * @param simulationBox the simulation box containing the molecular system
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     * @param logOutput the log output object for writing status messages
     */
    void readGuffDat(
        const Settings        &settings,
        molsys::SimulationBox &simulationBox,
        pot::GuffNonCoulomb   &guffNonCoulomb,
        out::LogOutput        &logOutput
    )
    {
        if (!isNeeded(settings))
            return;

        const auto &guffdatFileName = settings.fileSettings.get_guffDatFile();

        out::StdoutOutput::writeRead("Guffdat File", guffdatFileName);
        logOutput.writeRead("Guffdat File", guffdatFileName);

        bool isInterWaterModelSet =
            settings.waterModelSettings.isInterWaterModelSetAndNotNone();

        GuffDatReader guffDat(guffdatFileName);
        guffDat.setupGuffMaps(simulationBox, guffNonCoulomb);
        guffDat.read(
            simulationBox,
            settings.potentialSettings.get_nonCoulombRadiusCutoff(),
            guffNonCoulomb,
            settings.potentialSettings.get_nonCoulombType(),
            isInterWaterModelSet
        );
        guffDat.postProcessSetup(simulationBox, isInterWaterModelSet);
    }

    /**
     * @brief checks wether reading the guff.dat is necessary or not
     *
     * @details not necessary if:
     * - mm is not active
     * - force field non coulombics is active
     *
     * @return true
     * @return false
     */
    bool isNeeded(const Settings &settings)
    {
        if (!isMMActivated(settings.generalSettings.get_jobType()))
            return false;

        if (settings.forceFieldSettings.isNonCoulombicActive())
            return false;

        return true;
    }

    /**
     * @brief Construct a new Guff Dat Reader:: Guff Dat Reader object
     *
     * @param fileName the name of the guff.dat file to be read
     */
    GuffDatReader::GuffDatReader(std::string fileName)
        : _fileName(std::move(fileName))
    {
    }

    /**
     * @brief reads the guff.dat file
     *
     * @details the guff.dat file is read line by line. Each line is parsed and
     * the guffNonCoulombicPair is constructed. For further details about the
     * entries of the line see  the documentation of the guff.dat file.
     *
     * @throws exc::GuffDatException command line has not 28 entries
     */
    void GuffDatReader::read(
        const molsys::SimulationBox &simulationBox,
        const Distance              &nonCoulombicCutoff,
        pot::GuffNonCoulomb         &guffNonCoulomb,
        NonCoulombType               nonCoulombType,
        bool                         isInterWaterModelSet
    )
    {
        std::ifstream file(_fileName);
        std::string   line;

        while (getline(file, line))
        {
            line = utilities::removeComments(line, "#");

            if (line.empty())
            {
                ++_lineNumber;
                continue;
            }

            auto lineCommands = utilities::getLineCommands(line, _lineNumber);

            if (lineCommands.size() != defaults::NUMBER_OF_GUFF_ENTRIES)
            {
                const auto message = std::format(
                    "Invalid number of commands ({}) in line {} - {} are "
                    "allowed",
                    lineCommands.size(),
                    _lineNumber,
                    defaults::NUMBER_OF_GUFF_ENTRIES
                );
                throw exc::GuffDatException(message);
            }

            parseLine(
                lineCommands,
                simulationBox,
                nonCoulombicCutoff,
                guffNonCoulomb,
                nonCoulombType,
                isInterWaterModelSet
            );

            ++_lineNumber;
        }
    }

    /**
     * @brief constructs the guff dat 4d vectors
     *
     * @details resizes the 4d vectors of guffNonCoulomb and
     * _guffCoulombCoeffs in order to access elements with molTypes and
     * internal atomTypes
     *
     */
    void GuffDatReader::setupGuffMaps(
        const molsys::SimulationBox &simulationBox,
        pot::GuffNonCoulomb         &guffNonCoulomb
    )
    {
        const size_t nMolTypes = simulationBox.get_moleculeTypes().size();

        guffNonCoulomb.resizeGuff(nMolTypes);
        _guffCoulombCoeffs.resize(nMolTypes);
        _isGuffPairSet.resize(nMolTypes);

        for (size_t i = 0; i < nMolTypes; ++i)
        {
            guffNonCoulomb.resizeGuff(i, nMolTypes);
            _guffCoulombCoeffs[i].resize(nMolTypes);
            _isGuffPairSet[i].resize(nMolTypes);
        }

        for (MolTypeIndex i{0}; i < nMolTypes; ++i)
        {
            for (MolTypeIndex j{0}; j < nMolTypes; ++j)
            {
                const auto &molType    = simulationBox.get_moleculeTypes(i);
                const auto  nAtomTypes = molType.getNumberOfAtomTypes();

                guffNonCoulomb.resizeGuff(i.get(), j.get(), nAtomTypes);
                _guffCoulombCoeffs[i.get()][j.get()].resize(nAtomTypes);
                _isGuffPairSet[i.get()][j.get()].resize(nAtomTypes);
            }
        }

        for (MolTypeIndex i{0}; i < nMolTypes; ++i)
        {
            for (MolTypeIndex j{0}; j < nMolTypes; ++j)
            {
                const auto &molType1    = simulationBox.get_moleculeTypes(i);
                const auto  nAtomTypes1 = molType1.getNumberOfAtomTypes();

                for (MolecularAtomIndex k{0}; k < nAtomTypes1; ++k)
                {
                    const auto  &molType2 = simulationBox.get_moleculeTypes(j);
                    const size_t nAtomTypes2 = molType2.getNumberOfAtomTypes();

                    guffNonCoulomb
                        .resizeGuff(i.get(), j.get(), k.get(), nAtomTypes2);
                    _guffCoulombCoeffs[i.get()][j.get()][k.get()].resize(
                        nAtomTypes2
                    );
                    _isGuffPairSet[i.get()][j.get()][k.get()].resize(
                        nAtomTypes2
                    );

                    for (MolecularAtomIndex l{0}; l < nAtomTypes2; ++l)
                        _isGuffPairSet[i.get()][j.get()][k.get()][l.get()] =
                            false;
                }
            }
        }
    }

    /**
     * @brief parses a line from the guff.dat file
     *
     * @details the line is parsed and the guffNonCoulombicPair is constructed.
     * For further details about the entries of the line see the documentation
     * of the guff.dat file
     *
     * @param lineCommands the individual components of the line from the
     * guff.dat file, split by whitespace
     * @param simulationBox the simulation box containing the molecule types and
     * atom types
     * @param nonCoulombicCutoff the cutoff distance for non-coulombic
     * interactions
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     * @param nonCoulombType the type of non-coulombic interaction to be added
     * @param isInterWaterModelSet flag indicating if the inter-water model is
     * set
     *
     * æTODO: introduce keyword to ignore coulomb preFactors and use
     * moldescriptor instead
     *
     * @throws exc::GuffDatException if molecule or atom type is invalid
     */
    void GuffDatReader::parseLine(
        const std::vector<std::string> &lineCommands,
        const molsys::SimulationBox    &simulationBox,
        const Distance                 &nonCoulombicCutoff,
        pot::GuffNonCoulomb            &guffNonCoulomb,
        NonCoulombType                  nonCoulombType,
        bool                            isInterWaterModelSet
    )
    {
        const MolType moltype1{stoul(lineCommands[0])};
        const MolType moltype2{stoul(lineCommands[2])};

        if (bothMoltypesAreWaterType(
                moltype1,
                moltype2,
                simulationBox,
                isInterWaterModelSet
            ))
            return;

        molsys::MoleculeType molecule1;
        molsys::MoleculeType molecule2;

        try
        {
            molecule1 = simulationBox.findMoleculeType(moltype1);
            molecule2 = simulationBox.findMoleculeType(moltype2);
        }
        catch (const std::exception &)
        {
            throw exc::GuffDatException(
                std::format("Invalid molecule type in line {}", _lineNumber)
            );
        }

        AtomType atomType1{0};
        AtomType atomType2{0};

        try
        {
            atomType1 = molecule1.getInternalAtomType(
                ExtAtomType{stoul(lineCommands[1])}
            );
            atomType2 = molecule2.getInternalAtomType(
                ExtAtomType{stoul(lineCommands[3])}
            );
        }
        catch (const std::exception &)
        {
            throw exc::GuffDatException(
                std::format("Invalid atom type in line {}", _lineNumber)
            );
        }

        Distance rncCutoff = stod(lineCommands[4]) * angstrom;

        if (rncCutoff < 0.0)
            rncCutoff = nonCoulombicCutoff;

        constexpr auto coulombCoeffIndex = 5;
        const auto     coulombCoeff =
            stod(lineCommands[coulombCoeffIndex]) * kcal_per_mol * angstrom;
        std::vector<double> guffCoefficients;

        std::ranges::for_each(
            lineCommands | std::views::drop(coulombCoeffIndex + 1),
            [&guffCoefficients](const auto &entry)
            { guffCoefficients.push_back(stod(entry)); }
        );

        _guffCoulombCoeffs[moltype1.get() - 1][moltype2.get() - 1]
                          [atomType1.get()][atomType2.get()] = coulombCoeff;
        _guffCoulombCoeffs[moltype2.get() - 1][moltype1.get() - 1]
                          [atomType2.get()][atomType1.get()] = coulombCoeff;

        _isGuffPairSet[moltype1.get() - 1][moltype2.get() - 1][atomType1.get()]
                      [atomType2.get()] = true;
        _isGuffPairSet[moltype2.get() - 1][moltype1.get() - 1][atomType2.get()]
                      [atomType1.get()] = true;

        addNonCoulombPair(
            moltype1,
            moltype2,
            atomType1,
            atomType2,
            guffCoefficients,
            rncCutoff,
            guffNonCoulomb,
            nonCoulombType
        );
    }

    /**
     * @brief checks which nonCoulombic type is given and adds the corresponding
     * nonCoulombic pair
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficients
     * @param rncCutoff
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     * @param nonCoulombType the type of non-coulombic interaction to be added
     *
     * @throws exc::UserInputException if nonCoulombic type is invalid
     */
    void GuffDatReader::addNonCoulombPair(
        MolType                    molType1,
        MolType                    molType2,
        AtomType                   atomType1,
        AtomType                   atomType2,
        const std::vector<double> &coefficients,
        const Distance            &rncCutoff,
        pot::GuffNonCoulomb       &guffNonCoulomb,
        NonCoulombType             nonCoulombType
    )
    {
        switch (nonCoulombType)
        {
            case NonCoulombType::LJ:
            {
                addLennardJonesPair(
                    molType1,
                    molType2,
                    atomType1,
                    atomType2,
                    coefficients,
                    rncCutoff,
                    guffNonCoulomb
                );
                break;
            }
            case NonCoulombType::BUCKINGHAM:
            {
                addBuckinghamPair(
                    molType1,
                    molType2,
                    atomType1,
                    atomType2,
                    coefficients,
                    rncCutoff,
                    guffNonCoulomb
                );
                break;
            }
            case NonCoulombType::MORSE:
            {
                addMorsePair(
                    molType1,
                    molType2,
                    atomType1,
                    atomType2,
                    coefficients,
                    rncCutoff,
                    guffNonCoulomb
                );
                break;
            }
            case NonCoulombType::GUFF:
            {
                std::array<double, defaults::NUM_GUFF_COEFFICIENTS> coeffs;
                for (size_t i = 0; i < coefficients.size(); ++i)
                    coeffs.at(i) = coefficients[i];

                addGuffPair(
                    molType1,
                    molType2,
                    atomType1,
                    atomType2,
                    coeffs,
                    rncCutoff,
                    guffNonCoulomb
                );
                break;
            }
            case NonCoulombType::LJ_9_12:
            case NonCoulombType::NONE:
            {
                throw exc::UserInputException(
                    std::format(
                        "Invalid nonCoulombic type {} given",
                        NonCoulombTypeMeta::toString(nonCoulombType)
                    )
                );
            }
        }
    }

    /**
     * @brief adds a lennard jones pair to the guffNonCoulombic potential
     *
     * @details first guff coefficient is c6, third is c12
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficients
     * @param rncCutoff
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     */
    void GuffDatReader::addLennardJonesPair(
        MolType                    molType1,
        MolType                    molType2,
        AtomType                   atomType1,
        AtomType                   atomType2,
        const std::vector<double> &coefficients,
        const Distance            &rncCutoff,
        pot::GuffNonCoulomb       &guffNonCoulomb
    )
    {
        const auto params = LJParams{
            .c6  = coefficients[0] * kcal_per_mol * angstrom6,
            .c12 = coefficients[2] * kcal_per_mol * angstrom12
        };
        const auto LJPair = pot::LennardJonesPair(rncCutoff, params);

        const auto [eCutoff, fCutoff] = LJPair.calculate(rncCutoff);

        guffNonCoulomb.setGuffNonCoulPair(
            {molType1, molType2, atomType1, atomType2},
            std::make_shared<pot::LennardJonesPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );

        guffNonCoulomb.setGuffNonCoulPair(
            {molType2, molType1, atomType2, atomType1},
            std::make_shared<pot::LennardJonesPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );
    }

    /**
     * @brief adds a buckingham pair to the guffNonCoulombic potential
     *
     * @details first guff coefficient is a, second is dRho, third is c6
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficients
     * @param rncCutoff
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     */
    void GuffDatReader::addBuckinghamPair(
        MolType                    molType1,
        MolType                    molType2,
        AtomType                   atomType1,
        AtomType                   atomType2,
        const std::vector<double> &coefficients,
        const Distance            &rncCutoff,
        pot::GuffNonCoulomb       &guffNonCoulomb
    )
    {
        const auto params = BuckinghamParams{
            .scaling = coefficients[0] * kcal_per_mol,
            .dRho    = coefficients[1] / angstrom,
            .c6      = coefficients[2] * kcal_per_mol * angstrom6
        };
        const auto buckPair           = pot::BuckinghamPair(rncCutoff, params);
        const auto [eCutoff, fCutoff] = buckPair.calculate(rncCutoff);

        guffNonCoulomb.setGuffNonCoulPair(
            {molType1, molType2, atomType1, atomType2},
            std::make_shared<pot::BuckinghamPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );

        guffNonCoulomb.setGuffNonCoulPair(
            {molType2, molType1, atomType2, atomType1},
            std::make_shared<pot::BuckinghamPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );
    }

    /**
     * @brief adds a morse pair to the guffNonCoulombic potential
     *
     * @details first guff coefficient is the dissociationEnergy , second is the
     * wellWidth, third is the equilibriumDistance
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficients
     * @param rncCutoff
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     */
    void GuffDatReader::addMorsePair(
        MolType                    molType1,
        MolType                    molType2,
        AtomType                   atomType1,
        AtomType                   atomType2,
        const std::vector<double> &coefficients,
        const Distance            &rncCutoff,
        pot::GuffNonCoulomb       &guffNonCoulomb
    )
    {
        const auto params = MorseParams{
            .dissociationEnergy  = coefficients[0] * kcal_per_mol,
            .wellWidth           = coefficients[1] / angstrom,
            .equilibriumDistance = coefficients[2] * angstrom
        };

        const auto morsePair          = pot::MorsePair(rncCutoff, params);
        const auto [eCutoff, fCutoff] = morsePair.calculate(rncCutoff);

        guffNonCoulomb.setGuffNonCoulPair(
            {molType1, molType2, atomType1, atomType2},
            std::make_shared<pot::MorsePair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );

        guffNonCoulomb.setGuffNonCoulPair(
            {
                molType2,
                molType1,
                atomType2,
                atomType1,
            },
            std::make_shared<pot::MorsePair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                params
            )
        );
    }

    /**
     * @brief adds a guff pair to the guffNonCoulombic potential
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficients
     * @param rncCutoff
     * @param guffNonCoulomb the non-coulombic guff potential object to be
     * populated
     */
    void GuffDatReader::addGuffPair(
        MolType                                                    molType1,
        MolType                                                    molType2,
        AtomType                                                   atomType1,
        AtomType                                                   atomType2,
        const std::array<double, defaults::NUM_GUFF_COEFFICIENTS> &coefficients,
        const Distance                                            &rncCutoff,
        pot::GuffNonCoulomb &guffNonCoulomb
    )
    {
        const auto guffPair           = pot::GuffPair(rncCutoff, coefficients);
        const auto [eCutoff, fCutoff] = guffPair.calculate(rncCutoff);

        guffNonCoulomb.setGuffNonCoulPair(
            {molType1, molType2, atomType1, atomType2},
            std::make_shared<pot::GuffPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                coefficients
            )
        );

        guffNonCoulomb.setGuffNonCoulPair(
            {molType2, molType1, atomType2, atomType1},
            std::make_shared<pot::GuffPair>(
                rncCutoff,
                eCutoff,
                fCutoff,
                coefficients
            )
        );
    }

    /**
     * @brief post process guff.dat reading
     *
     * @details following steps are performed:
     * 1) check if all necessary guff pairs are set
     * 2) calculate the partial charges of the molecule types from the guff.dat
     * coulomb coefficients 3) check if the partial charges are in accordance
     * with all guff.dat entries
     *
     */
    void GuffDatReader::postProcessSetup(
        molsys::SimulationBox &simulationBox,
        bool                   isInterWaterModelSet
    )
    {
        checkNecessaryGuffPairs(simulationBox, isInterWaterModelSet);
        calculatePartialCharges(simulationBox);
        simulationBox.setPartialChargesOfMoleculesFromMoleculeTypes();

        checkPartialCharges(simulationBox, isInterWaterModelSet);
    }

    /**
     * @brief calculates the partial charges of the molecule types from the
     * guff.dat coulomb coefficients
     *
     * @details the partial charges are calculated via sqrt(coulombCoefficient /
     * _COULOMB_PREFACTOR_) of the self interactions and then set to the
     * molecule type
     *
     * @note the correct sign of the partial charge has already to be set in the
     * moldescriptor file - otherwise it is impossible to determine the sign of
     * the partial charge.
     *
     */
    void GuffDatReader::calculatePartialCharges(
        molsys::SimulationBox &simulationBox
    )
    {
        const auto nMolTypes = simulationBox.get_moleculeTypes().size();
        const auto waterType = simulationBox.get_waterType();

        // ATTENTION 1 based indexing for molecule types, i.e., MolTypeIndex
        // starts from 1
        for (MolTypeIndex i{1}; i <= nMolTypes; ++i)
        {
            const MolType molType{i.get()};
            // Skip water type molecules - their charges come from moldescriptor
            if (waterType.has_value() && molType == waterType.value())
                continue;

            auto *moleculeType = &(simulationBox.findMoleculeType(molType));
            const auto nAtoms  = moleculeType->getNumberOfAtoms();

            for (MolecularAtomIndex j{0}; j.get() < nAtoms; ++j)
            {
                const auto atomType = moleculeType->get_atomTypes(j);
                const auto coulombCoeff =
                    _guffCoulombCoeffs[i.get() - 1][i.get() - 1][atomType.get()]
                                      [atomType.get()];

                const auto prefactor     = coulombCoeff / coulomb_prefactor;
                const auto prefactorSqrt = mstd::sqrt(prefactor);
                const auto prefactorSign =
                    utilities::sign(moleculeType->get_partialCharges(j));
                const auto partialCharge = prefactorSqrt * prefactorSign;

                moleculeType->set_partialCharge(j, partialCharge);
            }
        }
    }

    /**
     * @brief checks if the partial charges are in accordance with all guff.dat
     * entries.
     *
     * @details The checks includes only moleculeTypes which are also used in
     * the simulationBox, meaning that only the used coulombCoefficient are
     * checked. All coulombCoefficient combinations have to be of the form q1 *
     * q2 * 1 / (4 * pi
     * * epsilon_0)
     *
     * @throws exc::GuffDatException if the partial charges are invalid
     *
     */
    void GuffDatReader::checkPartialCharges(
        const molsys::SimulationBox &simulationBox,
        bool                         isInterWaterModelSet
    )
    {
        const auto nMolTypes = simulationBox.get_moleculeTypes().size();

        for (size_t i = 0; i < nMolTypes; ++i)
        {
            const auto moleculeType1Optional =
                simulationBox.findMolecule(MolType{i + 1});

            molsys::Molecule moleculeType1;

            if (moleculeType1Optional == std::nullopt)
                continue;

            moleculeType1 = moleculeType1Optional.value();

            for (size_t j = 0; j < nMolTypes; ++j)
            {
                const auto moleculeType2Optional =
                    simulationBox.findMolecule(MolType{j + 1});

                molsys::Molecule moleculeType2;

                if (moleculeType2Optional == std::nullopt)
                    continue;

                if (bothMoltypesAreWaterType(
                        moleculeType1.get_moltype(),
                        moleculeType2Optional.value().get_moltype(),
                        simulationBox,
                        isInterWaterModelSet
                    ))
                    continue;

                moleculeType2 = moleculeType2Optional.value();

                const auto nAtomTypes1 = moleculeType1.getNumberOfAtomTypes();

                for (MolecularAtomIndex k{0}; k.get() < nAtomTypes1; ++k)
                {
                    const auto nAtomTypes2 =
                        moleculeType2.getNumberOfAtomTypes();
                    for (MolecularAtomIndex l{0}; l.get() < nAtomTypes2; ++l)
                    {
                        auto partialCharge1 = moleculeType1.getPartialCharge(k);
                        auto partialCharge2 = moleculeType2.getPartialCharge(l);

                        const auto coeff =
                            _guffCoulombCoeffs[i][j][k.get()][l.get()];
                        const auto chargeSquared =
                            partialCharge1 * partialCharge2;
                        const auto prefactor =
                            chargeSquared * coulomb_prefactor;

                        if (!utilities::compare(
                                prefactor,
                                coeff,
                                GUFF_DAT_COULOMB_PREFACTOR_THRESHOLD
                            ))
                        {
                            throw exc::GuffDatException(
                                std::format(
                                    "Invalid coulomb coefficient guff file for "
                                    "molecule types {} and {} and the {}. and "
                                    "the {}. atom type. The coulomb "
                                    "coefficient should be {} but is {}",
                                    i + 1,
                                    j + 1,
                                    k.get() + 1,
                                    l.get() + 1,
                                    prefactor.in(kcal_per_mol * angstrom),
                                    coeff
                                )
                            );
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief check if all necessary guff pairs are set
     *
     * @details the necessary guff pairs are determined by the molecule types
     * which are used in the simulation box in _molecules (defined by the
     * restart file and not in the moldescriptor file) - the moldescriptor can
     * have more molecule types than the actual simulation box (e.g. if the
     * moldescriptor is used for multiple simulations).
     *
     * @throws exc::GuffDatException if a necessary guff pair is not set
     */
    void GuffDatReader::checkNecessaryGuffPairs(
        const molsys::SimulationBox &simulationBox,
        bool                         isInterWaterModelSet
    )
    {
        const auto necessaryMoleculeTypes =
            simulationBox.findNecessaryMoleculeTypes();

        for (const auto &moleculeType1 : necessaryMoleculeTypes)
        {
            for (const auto &moleculeType2 : necessaryMoleculeTypes)
            {
                if (bothMoltypesAreWaterType(
                        moleculeType1.get_moltype(),
                        moleculeType2.get_moltype(),
                        simulationBox,
                        isInterWaterModelSet
                    ))
                    continue;

                const auto nAtoms1 = moleculeType1.getNumberOfAtoms();
                for (MolecularAtomIndex atomIndex1{0};
                     atomIndex1.get() < nAtoms1;
                     ++atomIndex1)
                {
                    const auto nAtoms2 = moleculeType2.getNumberOfAtoms();
                    for (MolecularAtomIndex atomIndex2{0};
                         atomIndex2.get() < nAtoms2;
                         ++atomIndex2)
                    {
                        if (!_isGuffPairSet
                                [moleculeType1.get_moltype().get() - 1]
                                [moleculeType2.get_moltype().get() - 1]
                                [moleculeType1.get_atomTypes(atomIndex1).get()]
                                [moleculeType2.get_atomTypes(atomIndex2).get()])
                        {
                            throw exc::GuffDatException(
                                std::format(
                                    "No guff pair set for molecule types {} "
                                    "and {} "
                                    "and "
                                    "atom types {} and "
                                    "the {}",
                                    moleculeType1.get_moltype().toString(),
                                    moleculeType2.get_moltype().toString(),
                                    moleculeType1
                                        .get_externalAtomTypes(atomIndex1)
                                        .toString(),
                                    moleculeType2
                                        .get_externalAtomTypes(atomIndex2)
                                        .toString()
                                )
                            );
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief Determine if both provided molecule types are of the
     *        water molecule type.
     *
     * This helper checks whether the inter-water model is enabled and whether
     * both molecule type indices match the simulation box's configured water
     * type. Note that molecule type indices are expected to be 1-based in the
     * surrounding code.
     *
     * @param molType1 1-based index of the first molecule type
     * @param molType2 1-based index of the second molecule type
     * @param simulationBox the simulation box containing the molecule types and
     * their configurations
     * @param isInterWaterModelSet flag indicating if the inter-water model is
     * enabled
     *
     * @return true if the inter-water model is set and both indices equal the
     *         configured water type; false otherwise
     */
    bool GuffDatReader::bothMoltypesAreWaterType(
        MolType                      molType1,
        MolType                      molType2,
        const molsys::SimulationBox &simulationBox,
        bool                         isInterWaterModelSet
    )
    {
        const auto waterType = simulationBox.get_waterType();

        return isInterWaterModelSet && waterType.has_value() &&
               molType1 == waterType.value() && molType2 == waterType.value();
    }

    /********************
     *                  *
     * standard setters *
     *                  *
     ********************/

    /**
     * @brief set the guffCoulombCoefficients
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param coefficient
     */
    void GuffDatReader::setGuffCoulombCoefficients(
        MolType                   molType1,
        MolType                   molType2,
        AtomType                  atomType1,
        AtomType                  atomType2,
        const EnergyLengthPerMol &coefficient
    )
    {
        _guffCoulombCoeffs[molType1.get()][molType2.get()][atomType1.get()]
                          [atomType2.get()] = coefficient;
    }

    /**
     * @brief set if a guff pair is set
     *
     * @param molType1
     * @param molType2
     * @param atomType1
     * @param atomType2
     * @param isSet
     */
    void GuffDatReader::setIsGuffPairSet(
        MolType  molType1,
        MolType  molType2,
        AtomType atomType1,
        AtomType atomType2,
        bool     isSet
    )
    {
        _isGuffPairSet[molType1.get()][molType2.get()][atomType1.get()]
                      [atomType2.get()] = isSet;
    }

    /********************
     *                  *
     * standard getters *
     *                  *
     ********************/

    /**
     * @brief Get the Guff Coulomb Coefficients object
     *
     * @return
     * std::vector<std::vector<std::vector<std::vector<EnergyLengthPerMol>>>>&
     */
    std::vector<std::vector<std::vector<std::vector<EnergyLengthPerMol>>>> &GuffDatReader::
        getGuffCoulombCoefficients()
    {
        return _guffCoulombCoeffs;
    }

    /**
     * @brief Get the Is Guff Pair Set object
     *
     * @return std::vector<std::vector<std::vector<std::vector<bool>>>>&
     */
    std::vector<std::vector<std::vector<std::vector<bool>>>> &GuffDatReader::
        getIsGuffPairSet()
    {
        return _isGuffPairSet;
    }

}   // namespace input::guffdat
