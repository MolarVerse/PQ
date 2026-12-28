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
#include "constraints.hpp"
#include "constraintsSetup.hpp"
#include "cvFileReader/cvFileReader.hpp"
#include "cvSetup.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "engine.hpp"
#include "engineFactory.hpp"
#include "enums/jobType.hpp"
#include "evaluator.hpp"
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
#include "manostat.hpp"
#include "manostatSetup.hpp"
#include "mdEngine.hpp"
#include "moldescriptorReader.hpp"
#include "nonCoulombPotential.hpp"
#include "optEngine.hpp"
#include "optimizer.hpp"
#include "optimizerSetup.hpp"
#include "outputFilesSetup.hpp"
#include "parameterFileReader.hpp"
#include "potentialSetup.hpp"
#include "qmCapableEngine.hpp"
#include "qmRunner.hpp"
#include "qmSetup.hpp"
#include "randomNumberGeneratorSetup.hpp"
#include "resetKineticsSetup.hpp"
#include "restartFileReader.hpp"
#include "ringPolymerSetup.hpp"
#include "settings.hpp"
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
    void setupRequestedJob(
        std::unique_ptr<engine::Engine>& engine,
        Settings&                        settings
    )
    {
        auto _ = scopedTimer(TimerId::Setup, "TotalSetup");

        startSetup();

        const auto& jobType = settings.generalSettings.get_jobType();

        writeEngineSetupInfo(jobType);

        engine::MDEngineData        mdEngineData{settings};
        engine::EngineData          engineData{settings};
        engine::OptEngineData       optEngineData;
        engine::QMCapableEngineData qmCapableEngineData;

        // needs to happen before readFiles(): the parameter file reader
        // dynamic_casts the non-Coulomb potential to its concrete type
        // while parsing the NONCOULOMBICS section
        std::unique_ptr<pot::NonCoulombPotential> nonCoulombPotential;
        if (isMMActivated(jobType))
            nonCoulombPotential = PotentialSetup::makeNonCoulombPotential(
                settings.forceFieldSettings
            );

        readFiles(
            settings,
            *engineData.simulationBox,
            *engineData.constraints,
            *engineData.forceField,
            nonCoulombPotential.get(),
            *engineData.intraNonBonded
        );

        cv::CVSpecManager   cvSpecManager;
        cv::BiasSpecManager biasSpecManager;
        input::cv::readCVFile(settings, cvSpecManager, biasSpecManager);

        // setupEngine() moves ownership of the non-Coulomb potential into the
        // potential, so keep a non-owning pointer for reading guff.dat
        auto* const nonCoulombPotentialPtr = nonCoulombPotential.get();

        setupEngine(
            settings,
            nonCoulombPotential,
            mdEngineData,
            engineData,
            optEngineData,
            qmCapableEngineData,
            cvSpecManager,
            biasSpecManager
        );

        // needs setup of engine before reading guff.dat
        if (input::guffdat::isNeeded(settings))
        {
            input::guffdat::readGuffDat(
                settings,
                *engineData.simulationBox,
                dynamic_cast<pot::GuffNonCoulomb&>(*nonCoulombPotentialPtr)
            );
        }

        setupOutputFiles(settings, *engineData.engineOutput);

        engine = engine::engineFactory.at(jobType)(
            settings,
            engineData,
            mdEngineData,
            optEngineData,
            qmCapableEngineData
        );

        if (isRingPolymerMDActivated(jobType))
            setupRingPolymer(*engine, settings, *engineData.simulationBox);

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
     * @param settings the settings of the simulation
     * @param nonCoulombPotential the non Coulomb potential (moved into engine)
     * @param mdEngineData the data of the MD engine
     * @param engineData the data of the engine
     * @param optEngineData the data of the optimization engine
     * @param qmCapableEngineData the data of the QM capable engine
     * @param cvSpecManager the collective variables read from the CV file
     * @param biasSpecManager the biases read from the CV file
     */
    void setupEngine(
        const Settings&                            settings,
        std::unique_ptr<pot::NonCoulombPotential>& nonCoulombPotential,
        engine::MDEngineData&                      mdEngineData,
        engine::EngineData&                        engineData,
        engine::OptEngineData&                     optEngineData,
        engine::QMCapableEngineData&               qmCapableEngineData,
        const cv::CVSpecManager&                   cvSpecManager,
        const cv::BiasSpecManager&                 biasSpecManager
    )
    {
        const auto& generalSettings = settings.generalSettings;
        const auto& jobType         = generalSettings.get_jobType();

        if (isQMActivated(jobType))
            setupQM(qmCapableEngineData.qmRunner, settings);

        if (isMDJobType(jobType))
        {
            setupRandomNumberGenerator(settings);
            setupResetKinetics(settings);
        }

        setupSimulationBox(
            settings,
            *engineData.physicalData,
            *engineData.simulationBox
        );

        // probably we should check this earlier for potentialsetup of celllist
        setupCellList(
            settings,
            engineData.potential,
            *engineData.cellList,
            *engineData.simulationBox
        );

        if (isMDJobType(jobType))
        {
            setupThermostat(settings, mdEngineData.thermostat);

            setupManostat(
                settings,
                *engineData.simulationBox,
                mdEngineData.manostat
            );
        }

        if (isMMActivated(jobType))
        {
            engineData.potential->setNonCoulombPotential(
                std::move(nonCoulombPotential)
            );

            setupPotential(
                settings,
                *engineData.potential,
                *engineData.simulationBox
            );

            setupIntraNonBonded(
                *engineData.intraNonBonded,
                settings,
                *engineData.simulationBox
            );
        }

        if (settings.forceFieldSettings.isActive())
        {
            setupForceField(settings, *engineData.forceField);
        }

        if (settings.waterModelSettings.isWaterModelSetAndNotNone())
        {
            setupWaterModel(
                settings,
                *engineData.simulationBox,
                *engineData.forceField,
                *engineData.constraints,
                engineData.intraWater,
                engineData.interWater
            );
        }

        setupConstraints(
            settings,
            *engineData.constraints,
            *engineData.simulationBox
        );

        if (isHybridJobType(jobType))
            setupHybrid(settings, *engineData.simulationBox);

        if (isOptJobType(jobType))
        {
            setupOptimizer(
                optEngineData.learningRateStrategy,
                optEngineData.evaluator,
                optEngineData.optimizer,
                settings,
                *engineData.simulationBox
            );
        }

        if (isMDJobType(jobType))
        {
            switch (generalSettings.get_integrator())
            {
                case IntegratorType::VELOCITY_VERLET:
                {
                    mdEngineData.integrator =
                        std::make_unique<integrator::VelocityVerlet>();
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
        }

        if (generalSettings.get_cvsActivated())
        {
            setupCVs(
                engineData.biasManager,
                *engineData.simulationBox,
                cvSpecManager,
                biasSpecManager
            );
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
