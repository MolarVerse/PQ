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

#include "simulationBoxSetup.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "atom.hpp"
#include "atomNumberMap.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "maxwellBoltzmann.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "outputMessages.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "simulationBoxSettings.hpp"
#include "stringUtilities.hpp"
#include "strongTypes.hpp"
#include "thermostatSettings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace setup
{

    /**
     * @brief wrapper to create SetupSimulationBox object and call setup
     *
     * @param engine
     */
    void setupSimulationBox(
        const Settings             &settings,
        physicalData::PhysicalData &physicalData,
        molsys::SimulationBox      &simulationBox
    )
    {
        out::LogOutput::get().writeSetup("simulation box", true);

        SimulationBoxSetup simulationBoxSetup(
            settings,
            physicalData,
            simulationBox
        );
        simulationBoxSetup.setup();
    }

    /**
     * @brief Construct a new Simulation Box Setup object
     *
     * @param physicalData
     */
    SimulationBoxSetup::SimulationBoxSetup(
        const Settings             &settings,
        physicalData::PhysicalData &physicalData,
        molsys::SimulationBox      &simulationBox
    )
        : _settings(settings),
          _simulationBox(simulationBox),
          _physicalData(physicalData)
    {
    }

    /**
     * @brief setup simulation box
     *
     */
    void SimulationBoxSetup::setup()
    {
        setAtomNames();
        setAtomTypes();
        if (_settings->forceFieldSettings.isNonCoulombicActive())
            setExternalVDWTypes();
        setPartialCharges();

        setAtomMasses();
        setAtomicNumbers();
        calculateTotalCharge();

        _simulationBox->calculateTotalMass();

        checkBoxSettings();
        checkRcCutoff();

        _simulationBox->calculateDegreesOfFreedom();
        _simulationBox->calculateCenterOfMassMolecules();

        checkZeroVelocities();
        initVelocities();

        writeSetupInfo();
    }

    /**
     * @brief set all atomNames in atoms from moleculeTypes
     *
     */
    void SimulationBoxSetup::setAtomNames()
    {
        auto setAtomNamesOfMolecule =
            [&simBox = *_simulationBox](auto &molecule)
        {
            const auto &molType = molecule.getMoltype();
            if (molType == MolType{0})
                return;

            const auto moleculeType  = simBox.findMoleculeType(molType);
            const auto numberOfAtoms = molecule.getNumberOfAtoms();

            for (AtomIndex i{0}; i.get() < numberOfAtoms; ++i)
                molecule.getAtom(i).setName(moleculeType.getAtomName(i));
        };

        std::ranges::for_each(
            _simulationBox->getMolecules(),
            setAtomNamesOfMolecule
        );

        std::ranges::for_each(
            _simulationBox->getAtoms(),
            [](auto &atom)
            {
                atom->setName(
                    utilities::firstLetterToUpperCaseCopy(atom->getName())
                );
            }
        );
    }

    /**
     * @brief set all external and internal atom types for _atoms from
     * _moleculeTypes
     *
     */
    void SimulationBoxSetup::setAtomTypes()
    {
        auto setAtomTypesOfMolecule =
            [&simBox = *_simulationBox](auto &molecule)
        {
            const auto &molType = molecule.getMoltype();

            if (molType == MolType{0})
                return;

            auto       moleculeType = simBox.findMoleculeType(molType);
            const auto nAtoms       = molecule.getNumberOfAtoms();

            for (AtomIndex i{0}; i.get() < nAtoms; ++i)
            {
                const auto externalAtomType =
                    moleculeType.getExternalAtomType(i);
                molecule.getAtom(i).setAtomType(moleculeType.getAtomType(i));
                molecule.getAtom(i).setExternalAtomType(externalAtomType);
            }
        };

        std::ranges::for_each(
            _simulationBox->getMolecules(),
            setAtomTypesOfMolecule
        );
    }

    /**
     * @brief set all external van der Waals types in atoms from moleculeTypes
     *
     */
    void SimulationBoxSetup::setExternalVDWTypes()
    {
        auto setExternalVDWTypesOfMolecule =
            [&simBox = *_simulationBox](auto &molecule)
        {
            const auto &molType = molecule.getMoltype();

            if (molType == MolType{0})
                return;

            auto       moleculeType = simBox.findMoleculeType(molType);
            const auto nAtoms       = molecule.getNumberOfAtoms();

            if (moleculeType.getExternalGlobalVDWTypes().size() != nAtoms)
            {
                throw exc::InternalException(
                    std::format(
                        "\nin simulationBoxSetup.cpp: setExternalVDWTypes()\n"
                        "Number of external VDW types ({}) does not match "
                        "number of atoms ({}) in molecule type {}",
                        moleculeType.getExternalGlobalVDWTypes().size(),
                        nAtoms,
                        molType.toString()
                    )
                );
            }

            for (AtomIndex i{0}; i.get() < nAtoms; ++i)
            {
                const auto extVDWType =
                    moleculeType.getExternalGlobalVDWTypes()[i.get()];
                molecule.getAtom(i).setExternalGlobalVDWType(extVDWType);
            }
        };

        std::ranges::for_each(
            _simulationBox->getMolecules(),
            setExternalVDWTypesOfMolecule
        );
    }

    /**
     * @brief set all partial charges in atoms from _moleculeTypes
     *
     */
    void SimulationBoxSetup::setPartialCharges()
    {
        auto setPartialChargesOfMolecule =
            [&simBox = *_simulationBox](auto &molecule)
        {
            const auto &molType = molecule.getMoltype();

            if (molType == MolType{0})
                return;

            auto        moleculeType = simBox.findMoleculeType(molType);
            const auto &nAtoms       = molecule.getNumberOfAtoms();

            for (AtomIndex i{0}; i.get() < nAtoms; ++i)
            {
                const auto partialCharge =
                    moleculeType.getPartialCharges()[i.get()];
                molecule.getAtom(i).setPartialCharge(partialCharge);
            }
        };

        std::ranges::for_each(
            _simulationBox->getMolecules(),
            setPartialChargesOfMolecule
        );
    }

    /**
     * @brief Sets the mass of each atom in the simulation box
     *
     * @throw MolDescriptorException if atom name is invalid
     */
    void SimulationBoxSetup::setAtomMasses()
    {
        auto setAtomMasses = [](::molsys::Molecule &molecule)
        {
            for (auto &atom : molecule.getAtoms()) atom->initMass();
        };

        auto &molecules = _simulationBox->getMolecules();
        std::ranges::for_each(molecules, setAtomMasses);
    }

    /**
     * @brief Sets the atomic number of each atom in the simulation box
     *
     * @throw MolDescriptorException if atom name is invalid
     */
    void SimulationBoxSetup::setAtomicNumbers()
    {
        auto setAtomicNumbers = [](::molsys::Molecule &molecule)
        {
            const auto nAtoms = molecule.getNumberOfAtoms();
            for (AtomIndex i{0}; i.get() < nAtoms; ++i)
            {
                const auto keyword =
                    utilities::toLowerCopy(molecule.getAtomName(i));

                if (!atomNumberMap.contains(keyword))
                {
                    throw exc::MolDescriptorException(
                        "Invalid atom name \"" + keyword + "\""
                    );
                }

                molecule.getAtom(i).setAtomicNumber(atomNumberMap.at(keyword));
            }
        };

        auto &molecules = _simulationBox->getMolecules();
        std::ranges::for_each(molecules, setAtomicNumbers);
    }

    /**
     * @brief Calculates the total charge of the simulation box
     */
    void SimulationBoxSetup::calculateTotalCharge()
    {
        Charge totalCharge = Charge::zero();

        auto calcMolCharge = [&totalCharge](const ::molsys::Molecule &mol)
        {
            const auto &charges = mol.getPartialCharges();
            totalCharge +=
                std::accumulate(charges.begin(), charges.end(), Charge::zero());
        };

        auto &molecules = _simulationBox->getMolecules();
        std::ranges::for_each(molecules, calcMolCharge);

        _simulationBox->setTotalCharge(totalCharge);
    }

    /**
     * @brief Checks if the box dimensions and density are set and calculates
     * the missing values
     *
     * @throw exc::UserInputException if box dimensions and density are not set
     * @throw UserInputExceptionWarning if density and box dimensions are set.
     * Density will be ignored.
     *
     * @note If density is set, box dimensions will be calculated from density.
     * @note If box dimensions are set, density will be calculated from box
     * dimensions.
     */
    void SimulationBoxSetup::checkBoxSettings()
    {
        const auto isDensitySet =
            _settings->simulationBoxSettings.is_densitySetByUser();
        const auto isBoxSet = _simulationBox->wasBoxSetViaStartFile();

        if (!isDensitySet && !isBoxSet)
            throw exc::UserInputException("Box dimensions and density not set");

        if (!isBoxSet)
        {
            _simulationBox->setDensity(
                _settings->simulationBoxSettings.get_density()
            );
            const auto boxDim = _simulationBox->calcBoxDimFromDensity();
            _simulationBox->setBox(molsys::OrthorhombicBox(boxDim), isBoxSet);
        }
        else if (!isDensitySet)
        {
            const auto volume = _simulationBox->getVolume();
            const auto density =
                _simulationBox->getTotalMass() / volume / avogadro_constant;

            _simulationBox->setDensity(density);
        }
        else
        {
            _simulationBox->setDensity(
                _settings->simulationBoxSettings.get_density()
            );
            const auto volume = _simulationBox->getVolume();
            const auto density =
                _simulationBox->getTotalMass() / volume / avogadro_constant;

            _simulationBox->setDensity(density);

            out::LogOutput::get().writeDensityWarning(true);
        }

        _physicalData->set_volume(_simulationBox->getVolume());
        _physicalData->set_density(_simulationBox->getDensity());
    }

    /**
     * @brief Checks if the cutoff radius is larger than half of the minimal box
     * dimension
     *
     * @throw InputFileException if cutoff radius is larger than half of the
     * minimal box dimension
     */
    void SimulationBoxSetup::checkRcCutoff()
    {
        const auto coulombCutoff =
            _settings->potentialSettings.get_coulombRadiusCutoff();
        const auto minDim = _simulationBox->getMinimalBoxDimension();

        if (coulombCutoff > minDim / 2.0)
        {
            throw exc::InputFileException(
                std::format(
                    "Rc cutoff is larger than half of the minimal box "
                    "dimension of {}.",
                    minDim
                )
            );
        }
    }

    /**
     * @brief Check if all velocities of the simulation box are 0
     *
     * @details If all velocities of the simulation box are 0, _zeroVelocities
     * is set to true
     */
    void SimulationBoxSetup::checkZeroVelocities()
    {
        constexpr auto epsilon    = 1e-10 * angstrom / s;
        const auto     velocities = _simulationBox->getVelocities();

        if ((std::ranges::any_of(
                velocities,
                [epsilon](const auto &vel)
                {
                    return mstd::abs(vel[0]) > epsilon ||
                           mstd::abs(vel[1]) > epsilon ||
                           mstd::abs(vel[2]) > epsilon;
                }
            )))
            setZeroVelocities(false);
        else
            setZeroVelocities(true);
    }

    /**
     * @brief Initialize the velocities of the simulation box
     *
     * @details If initializeVelocities is set, the velocities are initialized
     * with a Maxwell-Boltzmann distribution.
     */
    void SimulationBoxSetup::initVelocities()
    {
        const auto initializeVelocities =
            _settings->simulationBoxSettings.get_initializeVelocities();
        if (initializeVelocities == InitVelocities::FALSE ||
            (initializeVelocities == InitVelocities::TRUE &&
             !getZeroVelocities()))
            return;

        maxwellBoltzmann::MaxwellBoltzmann maxwellBoltzmann{
            _settings->generalSettings
        };
        maxwellBoltzmann.initializeVelocities(
            _simulationBox,
            _settings->kinetics.get_startTemperature()
        );
    }

    /**
     * @brief write setup info to log file
     *
     */
    void SimulationBoxSetup::writeSetupInfo() const
    {
        auto      &log    = out::LogOutput::get();
        const auto nAtoms = _simulationBox->getNumberOfAtoms();
        const auto mass   = _simulationBox->getTotalMass();
        const auto charge = _simulationBox->getTotalCharge();
        const auto dof    = _simulationBox->getDegreesOfFreedom();

        log.writeSetupInfo(std::format("number of atoms:   {:8d}", nAtoms));
        log.writeSetupInfo(
            std::format(
                "total mass:        {:14.5f} g/mol",
                mass.numerical_value_in(g_per_mol)   // amu matches g/mol
            )
        );
        log.writeSetupInfo(
            std::format(
                "total charge:      {:14.5f}",
                charge.numerical_value_in(elementary_charge)
            )
        );
        log.writeSetupInfo(std::format("unconstrained DOF: {:8d}", dof));
        log.writeEmptyLine();

        const auto density   = _simulationBox->getDensity();
        const auto volume    = _simulationBox->getVolume();
        const auto volumeStr = std::format(
            "{:14.5f} {}³",
            volume.numerical_value_in(angstrom * angstrom * angstrom),
            out::ANGSTROM
        );

        log.writeSetupInfo(
            std::format(
                "density:         {:14.5f} kg/L",
                density.numerical_value_in(kg_per_litre)
            )
        );
        log.writeSetupInfo(std::format("volume:          {}", volumeStr));
        log.writeEmptyLine();

        const auto boxA = _simulationBox->getBoxDimensions()[0];
        const auto boxB = _simulationBox->getBoxDimensions()[1];
        const auto boxC = _simulationBox->getBoxDimensions()[2];

        const auto boxAStr = std::format(
            "{:14.5f} {}",
            boxA.numerical_value_in(angstrom),
            out::ANGSTROM
        );
        const auto boxBStr = std::format(
            "{:14.5f} {}",
            boxB.numerical_value_in(angstrom),
            out::ANGSTROM
        );
        const auto boxCstr = std::format(
            "{:14.5f} {}",
            boxC.numerical_value_in(angstrom),
            out::ANGSTROM
        );

        const auto alpha = _simulationBox->getBoxAngles()[0];
        const auto beta  = _simulationBox->getBoxAngles()[1];
        const auto gamma = _simulationBox->getBoxAngles()[2];

        const auto alphaStr =
            std::format("{:14.5f}°", alpha.numerical_value_in(deg));
        const auto betaStr =
            std::format("{:14.5f}°", beta.numerical_value_in(deg));
        const auto gammaStr =
            std::format("{:14.5f}°", gamma.numerical_value_in(deg));

        log.writeSetupInfo(
            std::format("box dimensions:  {} {} {}", boxAStr, boxBStr, boxCstr)
        );
        log.writeSetupInfo(
            std::format(
                "box angles:      {}  {}  {}",
                alphaStr,
                betaStr,
                gammaStr
            )
        );
        log.writeEmptyLine();

        const auto coulombCutoff =
            _settings->potentialSettings.get_coulombRadiusCutoff();
        const auto coulombCutoffStr = std::format(
            "{:14.5f} {}",
            coulombCutoff.numerical_value_in(angstrom),
            out::ANGSTROM
        );

        log.writeSetupInfo(
            std::format("coulomb cutoff:  {}", coulombCutoffStr)
        );
        log.writeEmptyLine();

        const auto initVelocities =
            _settings->simulationBoxSettings.get_initializeVelocities();

        if (initVelocities == InitVelocities::TRUE && !getZeroVelocities())
        {
            log.writeSetupWarning(
                std::format(
                    "Ignoring 'init_velocities' because non-zero velocities in "
                    "\"{}\"",
                    _settings->fileSettings.get_startFile()
                ),
                true
            );
        }

        const auto startTemperature =
            _settings->kinetics.get_startTemperature();

        const auto jobType = _settings->generalSettings.get_jobType();

        // ring polymer beads get Maxwell-Boltzmann velocities on their own
        if (initVelocities == InitVelocities::FALSE && getZeroVelocities() &&
            startTemperature > Temperature::zero() && isMDJobType(jobType) &&
            !isRingPolymerMDActivated(jobType))
        {
            log.writeSetupWarning(
                std::format(
                    "All velocities in \"{}\" are zero: the MD starts at 0 K. "
                    "Set 'init_velocities = true' to draw them from a "
                    "Maxwell-Boltzmann distribution; 'start_temp' only starts "
                    "the temperature ramp",
                    _settings->fileSettings.get_startFile()
                ),
                true
            );
        }

        if ((initVelocities == InitVelocities::TRUE && getZeroVelocities()) ||
            initVelocities == InitVelocities::FORCE)
        {
            log.writeSetupInfo(
                "velocities initialized with Maxwell-Boltzmann distribution"
            );
        }
        else
        {
            log.writeSetupInfo(
                std::format(
                    "velocities taken from start file \"{}\"",
                    _settings->fileSettings.get_startFile()
                )
            );
        }
        log.writeEmptyLine();
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief sets if the velocities in the start file are zero
     *
     */
    void SimulationBoxSetup::setZeroVelocities(bool zeroVelocities)
    {
        _zeroVelocities = zeroVelocities;
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief returns if the velocities in the start file are zero
     *
     * @return bool
     */
    bool SimulationBoxSetup::getZeroVelocities() { return _zeroVelocities; }

}   // namespace setup
