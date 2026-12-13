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

#include "celllistSetup.hpp"
#include "constraintsSetup.hpp"
#include "cvFileReader/cvFileReader.hpp"
#include "cvSetup.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "engine.hpp"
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
#include "intraNonBondedReader.hpp"
#include "intraNonBondedSetup.hpp"
#include "logOutput.hpp"
#include "manostatSetup.hpp"
#include "moldescriptorReader.hpp"
#include "nonCoulombPotential.hpp"
#include "optimizerSetup.hpp"
#include "outputFilesSetup.hpp"
#include "parameterFileReader.hpp"
#include "potentialSetup.hpp"
#include "qmSetup.hpp"
#include "randomNumberGeneratorSetup.hpp"
#include "resetKineticsSetup.hpp"
#include "restartFileReader.hpp"
#include "ringPolymerSetup.hpp"
#include "simulationBoxSetup.hpp"
#include "stdoutOutput.hpp"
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

        setupOutputFiles(engine);

        writeEngineSetupInfo(
            engine.getLogOutput(),
            engine.getSettings().generalSettings.get_jobType()
        );

        // needs to happen before readFiles(): the parameter file reader
        // dynamic_casts the non-Coulomb potential to its concrete type
        // while parsing the NONCOULOMBICS section
        std::unique_ptr<pot::NonCoulombPotential> nonCoulombPotentialPtr;
        if (isMMActivated(engine.getSettings().generalSettings.get_jobType()))
            nonCoulombPotentialPtr = PotentialSetup::makeNonCoulombPotential(
                engine.getSettings().forceFieldSettings
            );

        readFiles(
            settings,
            engine.get_simulationBox(),
            engine.get_constraints(),
            *engine.getForceField(),
            engine.getLogOutput(),
            nonCoulombPotentialPtr.get(),
            engine.get_intraNonBonded()
        );

        cv::CVSpecManager   manager;
        cv::BiasSpecManager biasManager;
        input::cv::readCVFile(settings, manager, biasManager);

        if (nonCoulombPotentialPtr != nullptr)
        {
            engine.getPotential()->setNonCoulombPotential(
                std::move(nonCoulombPotentialPtr)
            );
        }

        setupEngine(engine, settings, manager, biasManager);

        // needs setup of engine before reading guff.dat
        if (input::guffdat::isNeeded(settings))
        {
            input::guffdat::readGuffDat(
                settings,
                engine.get_simulationBox(),
                dynamic_cast<pot::GuffNonCoulomb&>(
                    engine.getPotential()->getNonCoulombPotential()
                ),
                engine.getLogOutput()
            );
        }

        endSetup(engine);
    }

    /**
     * @brief start the setup
     *
     */
    void startSetup() { out::StdoutOutput::writeHeader(); }

    /**
     * @brief end the setup
     *
     * @param engine
     */
    void endSetup(engine::Engine& engine)
    {
        out::StdoutOutput::writeSetupCompleted();
        engine.getLogOutput().writeSetupCompleted();
    }

    /**
     * @brief reads all the files needed for the simulation
     *
     * @param settings Reference to the Settings object containing all the
     * necessary configuration for the simulation, including Nose-Hoover,
     * timings, and potential settings.
     * @param simulationBox the simulation box that is filled from the files
     * @param constraints the constraints that are read from the files
     * @param forceField the force field that is read from the files
     * @param logOutput the log output the reading is reported to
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
        out::LogOutput&                 logOutput,
        pot::NonCoulombPotential*       nonCoulombPotential,
        intraNonBonded::IntraNonBonded& intraNonBonded
    )
    {
        input::molDescriptor::readMolDescriptor(
            simulationBox,
            settings,
            logOutput
        );

        input::restartFile::readRestartFile(settings, simulationBox, logOutput);

        // topology file reading
        {
            input::topology::readTopologyFile(
                settings,
                simulationBox,
                &forceField,
                &constraints,
                logOutput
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
                &forceField,
                logOutput
            );
        }

        input::intraNonBondedReader::readIntraNonBondedFile(
            settings,
            simulationBox,
            intraNonBonded,
            logOutput
        );
    }

    /**
     * @brief setup the engine
     *
     * @param engine
     */
    void setupEngine(
        engine::Engine&            engine,
        const Settings&            settings,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    )
    {
        const auto& generalSettings = settings.generalSettings;

        if (isQMActivated(generalSettings.get_jobType()))
            setupQM(engine);

        if (isMDJobType(generalSettings.get_jobType()))
        {
            switch (generalSettings.get_integrator())
            {
                case IntegratorType::VELOCITY_VERLET:
                {
                    auto& mdEngine = dynamic_cast<engine::MDEngine&>(engine);
                    mdEngine.makeIntegrator(integrator::VelocityVerlet());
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
            setupRandomNumberGenerator(engine);
            setupResetKinetics(engine);
        }

        setupSimulationBox(engine);

        setupCellList(engine);

        if (isMDJobType(generalSettings.get_jobType()))
        {
            setupThermostat(engine);

            setupManostat(engine);
        }

        if (isMMActivated(generalSettings.get_jobType()))
        {
            setupPotential(engine);

            setupIntraNonBonded(engine);
        }

        if (settings.forceFieldSettings.isActive())
            setupForceField(engine);

        if (settings.waterModelSettings.isWaterModelSetAndNotNone())
            setupWaterModel(engine);

        setupConstraints(engine);

        if (isMDJobType(generalSettings.get_jobType()))
            setupRingPolymer(engine);

        if (isHybridJobType(generalSettings.get_jobType()))
            setupHybrid(engine);

        if (isOptJobType(generalSettings.get_jobType()))
            setupOptimizer(engine);

        if (generalSettings.get_cvsActivated())
            setupCVs(engine, cvSpecManager, biasSpecManager);

        engine.getLogOutput().flushQueuedWarnings();
    }

    /**
     * @brief Writes the engine setup information to the log output.
     *
     * This function logs the general engine setup information, including
     * the time step, starting step count, and the total number of steps.
     *
     * @param logOutput The log output object to which the engine setup
     * information will be written.
     * @param jobType The type of job for which the engine is being set up.
     */
    void writeEngineSetupInfo(out::LogOutput& logOutput, JobType jobType)
    {
        const auto msg = std::format(
            "Engine for jobType: {}",
            JobTypeMeta::toString(jobType)
        );
        logOutput.writeSetup(msg);
        out::StdoutOutput::writeSetup(msg);
    }

}   // namespace setup
