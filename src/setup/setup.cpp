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

#include "setup.hpp"

#include <format>
#include <memory>

#include "celllist.hpp"
#include "celllistSetup.hpp"
#include "constraintsSetup.hpp"
#include "engine.hpp"
#include "enums/jobType.hpp"
#include "forceFieldClass.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "forceFieldSettings.hpp"
#include "forceFieldSetup.hpp"
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "guffDatReader.hpp"
#include "guffNonCoulomb.hpp"
#include "hybridSetup.hpp"
#include "inputFileReader.hpp"
#include "interWater.hpp"
#include "intraNonBonded.hpp"
#include "intraNonBondedReader.hpp"
#include "intraNonBondedSetup.hpp"
#include "intraWater.hpp"
#include "logOutput.hpp"
#include "manostatSetup.hpp"
#include "mdEngine.hpp"
#include "moldescriptorReader.hpp"
#include "nonCoulombPotential.hpp"
#include "optimizerSetup.hpp"
#include "outputFilesSetup.hpp"
#include "parameterFileReader.hpp"
#include "potentialSetup.hpp"
#include "qmCapableEngine.hpp"
#include "qmSetup.hpp"
#include "randomNumberGeneratorSetup.hpp"
#include "resetKineticsSetup.hpp"
#include "restartFileReader.hpp"
#include "ringPolymerSetup.hpp"
#include "simulationBox.hpp"
#include "simulationBoxSetup.hpp"
#include "stdoutOutput.hpp"
#include "thermostat.hpp"
#include "thermostatSetup.hpp"
#include "topologyReader.hpp"
#include "velocityVerlet.hpp"
#include "waterModelSettings.hpp"
#include "waterModelSetup.hpp"

namespace setup
{

    /**
     * @brief setup the engine
     *
     * @param engine The engine to set up.
     * @param settings Reference to the Settings object containing all the
     * necessary configuration for the simulation, including Nose-Hoover,
     * timings, and potential settings.
     */
    void setupRequestedJob(engine::Engine& engine, Settings& settings)
    {
        auto _ = scopedTimer(TimerId::Setup, "TotalSetup");

        startSetup();

        const auto& jobType = settings.generalSettings.get_jobType();

        writeEngineSetupInfo(jobType);

        // needs to happen before readFiles(): the parameter file reader
        // dynamic_casts the non-Coulomb potential to its concrete type
        // while parsing the NONCOULOMBICS section
        std::unique_ptr<pot::NonCoulombPotential> nonCoulombPotential;
        if (isMMActivated(jobType))
            nonCoulombPotential = PotentialSetup::makeNonCoulombPotential(
                settings.forceFieldSettings
            );

        molsys::SimulationBox          simulationBox;
        ff::ForceField                 forceField{settings.hybridSettings};
        intraNonBonded::IntraNonBonded intraNonBonded;

        readFiles(
            settings,
            simulationBox,
            engine.get_constraints(),
            forceField,
            nonCoulombPotential.get(),
            intraNonBonded
        );

        setupEngine(
            settings,
            engine,
            simulationBox,
            nonCoulombPotential,
            forceField,
            intraNonBonded
        );

        // needs setup of engine before reading guff.dat
        if (input::guffdat::isNeeded(settings))
        {
            input::guffdat::readGuffDat(
                settings,
                simulationBox,
                dynamic_cast<pot::GuffNonCoulomb&>(*nonCoulombPotential)
            );
        }

        setupOutputFiles(engine);
        engine.setSimulationBox(
            std::make_unique<molsys::SimulationBox>(std::move(simulationBox))
        );

        endSetup();
    }

    /**
     * @brief start the setup
     *
     */
    void startSetup() { out::StdoutOutput::writeHeader(); }

    /**
     * @brief end the setup
     *
     */
    void endSetup() { out::LogOutput::get().writeSetupCompleted(true); }

    /**
     * @brief reads all the files needed for the simulation
     *
     * @param settings Reference to the Settings object containing all the
     * necessary configuration for the simulation, including Nose-Hoover,
     * timings, and potential settings.
     * @param simulationBox the simulation box that is filled from the files
     * @param constraints the constraints that are read from the files
     * @param forceField the force field that is read from the files
     * @param nonCoulombPotential the non Coulomb potential that is read from
     * the files
     * @param intraNonBonded the intra non bonded interactions that are read
     * from the files
     */
    void readFiles(
        Settings&                       settings,
        molsys::SimulationBox&          simulationBox,
        constraints::Constraints&       constraints,
        ff::ForceField&                 forceField,
        pot::NonCoulombPotential*       nonCoulombPotential,
        intraNonBonded::IntraNonBonded& intraNonBonded
    )
    {
        input::molDescriptor::readMolDescriptor(simulationBox, settings);

        input::restartFile::readRestartFile(settings, simulationBox);

        // topology file reading
        {
            input::topology::readTopologyFile(
                settings,
                simulationBox,
                &forceField,
                &constraints
            );
        }

        // parameter file reading and processing for non-coulomb potential
        // settings
        if (nonCoulombPotential != nullptr)
        {
            // should be removed at some point
            pot::ForceFieldNonCoulomb* ffPot = nullptr;
            if (auto* ffPot_ =
                    dynamic_cast<pot::ForceFieldNonCoulomb*>(nonCoulombPotential
                    ))
                ffPot = ffPot_;

            input::parameterFile::readParameterFile(
                settings,
                ffPot,
                &forceField
            );
        }

        input::intraNonBondedReader::readIntraNonBondedFile(
            settings,
            simulationBox,
            intraNonBonded
        );
    }

    /**
     * @brief setup the engine
     *
     * @param engine
     */
    void setupEngine(
        const Settings&                            settings,
        engine::Engine&                            engine,
        molsys::SimulationBox&                     simulationBox,
        std::unique_ptr<pot::NonCoulombPotential>& nonCoulombPotential,
        ff::ForceField&                            forceField,
        intraNonBonded::IntraNonBonded&            intraNonBonded
    )
    {
        const auto& generalSettings = settings.generalSettings;
        const auto& jobType         = generalSettings.get_jobType();

        std::unique_ptr<QM::QMRunner> qmRunner;
        if (isQMActivated(jobType))
            setupQM(qmRunner, settings);

        if (isMDJobType(jobType))
        {
            setupRandomNumberGenerator(settings);
            setupResetKinetics(settings);
        }

        physicalData::PhysicalData physicalData;
        setupSimulationBox(settings, physicalData, simulationBox);

        molsys::CellList                cellList;
        std::unique_ptr<pot::Potential> potential;
        // probably we should check this earlier for potentialsetup of celllist
        setupCellList(settings, potential, cellList, simulationBox);

        std::unique_ptr<thermostat::Thermostat> thermostat;
        if (isMDJobType(jobType))
        {
            setupThermostat(settings, thermostat);

            setupManostat(settings, simulationBox);
        }

        if (isMMActivated(jobType))
        {
            potential->setNonCoulombPotential(std::move(nonCoulombPotential));

            setupPotential(settings, *potential, simulationBox);
            engine.setPotential(std::move(potential));

            setupIntraNonBonded(intraNonBonded, settings, simulationBox);
            engine.setIntraNonBonded(
                std::make_unique<intraNonBonded::IntraNonBonded>(intraNonBonded)
            );
        }

        if (settings.forceFieldSettings.isActive())
        {
            setupForceField(settings, forceField);
        }

        constraints::Constraints constraints{settings.constraintSettings};
        std::unique_ptr<waterModel::IntraWater> intraWater;
        std::unique_ptr<waterModel::InterWater> interWater;
        if (settings.waterModelSettings.isWaterModelSetAndNotNone())
        {
            setupWaterModel(
                settings,
                simulationBox,
                forceField,
                constraints,
                intraWater,
                interWater
            );
            engine.setInterWater(std::move(interWater));
            engine.setIntraWater(std::move(intraWater));
        }

        engine.setForceField(
            std::make_shared<ff::ForceField>(std::move(forceField))
        );

        setupConstraints(settings, constraints, simulationBox);

        engine.setConstraints(
            std::make_unique<constraints::Constraints>(std::move(constraints))
        );

        if (isHybridJobType(jobType))
            setupHybrid(settings, simulationBox);

        if (isOptJobType(jobType))
            setupOptimizer(engine, settings, simulationBox);

        engine.setPhysicalData(
            std::make_unique<physicalData::PhysicalData>(physicalData)
        );
        if (isQMActivated(jobType))
        {
            // TODO: move this to a different place as soon as rework is done
            auto* qmEngine = dynamic_cast<engine::QMCapableEngine*>(&engine);
            if (qmEngine == nullptr)
                throw exc::InputFileException(
                    "QM engine is not properly initialized for QM job type"
                );

            qmEngine->setQMRunner(std::move(qmRunner));
        }
        if (isMDJobType(jobType))
        {
            auto* mdEngine = dynamic_cast<engine::MDEngine*>(&engine);
            if (mdEngine == nullptr)
                throw exc::InputFileException(
                    "MD engine is not properly initialized for MD job type"
                );

            switch (generalSettings.get_integrator())
            {
                case IntegratorType::VELOCITY_VERLET:
                {
                    mdEngine->setIntegrator(
                        std::make_unique<integrator::VelocityVerlet>()
                    );
                    break;
                }
                case IntegratorType::NONE:
                {
                    throw exc::InputFileException(
                        "Integrator is not set for MD simulation - please set "
                        "it "
                        "in the input file"
                    );
                }
            }
            mdEngine->setThermostat(std::move(thermostat));

            if (isMDJobType(jobType))
                setupRingPolymer(engine, settings, simulationBox);
        }

        out::LogOutput::get().flushQueuedWarnings();
    }

    /**
     * @brief Writes the engine setup information to the log output.
     *
     * This function logs the general engine setup information, including
     * the time step, starting step count, and the total number of steps.
     *
     * @param jobType The type of job for which the engine is being set up.
     */
    void writeEngineSetupInfo(JobType jobType)
    {
        const auto msg = std::format(
            "Engine for jobType: {}",
            JobTypeMeta::toString(jobType)
        );
        out::LogOutput::get().writeSetup(msg, true);
    }

}   // namespace setup
