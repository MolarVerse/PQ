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

#include "mdEngine.hpp"

#include "constraintSettings.hpp"
#include "constraints.hpp"
#include "cvs/bias/biasManager.hpp"
#include "engineOutput.hpp"
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "hybridConfigurator.hpp"
#include "integrator.hpp"
#include "interrupt.hpp"
#include "kinetics.hpp"
#include "logOutput.hpp"
#include "manostat.hpp"
#include "manostatFactory.hpp"
#include "outputFileSettings.hpp"
#include "physicalData.hpp"
#include "resetKinetics.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "terminalProgressBar.hpp"
#include "thermostat.hpp"
#include "timingsSettings.hpp"
#include "virial.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

namespace engine
{

    /**
     * @brief Constructor for MDEngineData
     *
     * @details Initializes the integrator, thermostat, and manostat components
     * required for molecular dynamics simulations. The integrator is set to
     * nullptr, while the thermostat and manostat are initialized with default
     * settings or settings provided by the user.
     */
    MDEngineData::MDEngineData(const Settings &settings)
        : integrator(nullptr),
          thermostat(std::make_unique<thermostat::Thermostat>()),
          manostat(
              std::make_unique<manostat::Manostat>(settings.manostatSettings)
          )
    {
    }
    MDEngineData::~MDEngineData() = default;

    /**
     * @brief Constructor for MDEngine
     *
     * @details This constructor initializes the MDEngine with default settings.
     */
    MDEngine::MDEngine(
        const Settings &settings,
        EngineData     &engineData,
        MDEngineData   &mdEngineData
    )
        : Engine(settings, engineData),
          _resetKinetics(
              std::make_unique<kinetics::ResetKinetics>(settings.resetKinetics)
          ),
          _kinetics(std::make_unique<kinetics::Kinetics>(settings.kinetics)),
          _hybridConfigurator(
              std::make_unique<configurator::HybridConfigurator>(
                  settings.hybridSettings
              )
          ),
          _integrator(
              mdEngineData.integrator ? std::move(mdEngineData.integrator)
                                      : nullptr
          ),
          _thermostat(std::move(mdEngineData.thermostat)),
          _manostat(std::move(mdEngineData.manostat))
    {
    }

    MDEngine::~MDEngine() = default;

    /**
     * @brief Run the simulation for numberOfSteps steps.
     *
     */
    void MDEngine::run()
    {
        auto &physData = *_get_physicalData();
        physData.calculateKinetics(*_get_simulationBox());

        auto &logOutput = out::LogOutput::get();
        logOutput.writeInitialMomentum(norm(physData.get_momentum()));

        const auto nSteps = _get_settings()->timings.get_numberOfSteps();
        utilities::TerminalProgressBar bar(static_cast<int>(nSteps));

        for (; getStep() <= nSteps; _setStep(getStep() + 1))
        {
            utilities::throwIfInterrupted();

            bar.update();
            takeStep();

            writeOutput();
            deleteTmpFiles();
        }

        auto &engineOutput = *_get_engineOutput();
        engineOutput.waitForFrames();
        engineOutput.getTrajOutput().close();

        timings::GlobalTimer::get().stopSimulationTimer();

        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

#ifdef WITH_MPI
        if (mpi::MPI::isRoot())
#endif
        {
            engineOutput.writeReferencesFile();

            engineOutput.writeTimingsFile();
        }

        logOutput.writeEndedNormally(elapsedTime, true);
    }

    /**
     * @brief MD Loop before force calculation.
     *
     */
    void MDEngine::takeStepBeforeForces()
    {
        auto       &simBox   = *_get_simulationBox();
        const auto &timeStep = _get_settings()->timings.get_timeStep();
        _thermostat->applyThermostatHalfStep(
            simBox,
            *_get_physicalData(),
            _kinetics->getCurrentTargetTemperature(),
            timeStep
        );

        if (_get_settings()->constraintSettings.isMShakeActivated())
            simBox.updateOldPositions();

        _integrator->firstStep(simBox, timeStep);

        _get_constraints()->applyShake(simBox, timeStep);
    }

    /**
     * @brief MD Loop after force calculation.
     *
     */
    void MDEngine::takeStepAfterForces()
    {
        auto &simBox   = *_get_simulationBox();
        auto &physData = *_get_physicalData();

        _resetKinetics->resetForces(getStep(), simBox);

        const auto &timingsSettings = _get_settings()->timings;
        const auto &timeStep        = timingsSettings.get_timeStep();

        _get_constraints()->applyDistanceConstraints(
            simBox,
            physData,
            calculateTotalSimulationTime(
                timeStep,
                timingsSettings.get_startingTime()
            )
        );

        _get_constraints()->calculateConstraintBondRefs(simBox);

        const auto jobType = _get_settings()->generalSettings.get_jobType();
        if (!isHybridJobType(jobType))
        {
            const auto virial = virial::intraMolecularVirialCorrection(
                simBox,
                _get_settings()->manostatSettings
            );
            physData.addVirial(virial);
        }

        _thermostat->applyThermostatOnForces(
            simBox,
            _kinetics->getCurrentTargetTemperature()
        );

        _integrator->secondStep(*_get_simulationBox(), timeStep);

        _get_constraints()->applyRattle(*_get_simulationBox());

        _get_physicalData()->addVirial(
            _get_constraints()->calculateVirial(
                (*_get_simulationBox()),
                _get_settings()->manostatSettings.get_virial(),
                timeStep
            )
        );

        _thermostat->applyThermostat(
            simBox,
            physData,
            _kinetics->getCurrentTargetTemperature(),
            timeStep
        );

        physData.calculateKinetics(simBox);

        const auto &currentTargetTemperature =
            _kinetics->getCurrentTargetTemperature();

        _manostat->applyManostat(
            simBox,
            physData,
            currentTargetTemperature,
            timeStep,
            _get_settings()->potentialSettings.get_coulombRadiusCutoff()
        );

        const auto driftWarning =
            _resetKinetics->checkMomentumDrift(getStep(), physData, simBox);

        if (driftWarning)
        {
            out::LogOutput::get().writeSetupWarning(*driftWarning, true);
        }

        _resetKinetics
            ->reset(getStep(), physData, simBox, currentTargetTemperature);

        _kinetics->applyTemperatureRamping();

        if (isQMOnlyJobType(jobType))
        {
            const auto nQMAtoms = simBox.getNumberOfActiveAtoms();
            physData.set_nQMAtoms(static_cast<double>(nQMAtoms));
        }
    }

    /**
     * @brief Wrapper function to calculate forces.
     *
     * This function resets all forces in the simulation box and then calls
     * the actual force calculation routine.
     */
    void MDEngine::calculateForcesWrapper()
    {
        _get_simulationBox()->resetAllForces();
        calculateForces();
        _get_biasManager()->apply(
            (*_get_simulationBox()),
            (*_get_physicalData())
        );
    }

    /**
     * @brief Takes one step in the simulation.
     *
     */
    void MDEngine::takeStep()
    {
        takeStepBeforeForces();

        calculateForcesWrapper();

        takeStepAfterForces();
    }

    /**
     * @brief Writes output files.
     *
     * @details output files are written if the step is a multiple of the output
     * frequency.
     *
     */
    void MDEngine::writeOutput()
    {
        const auto &settings     = *_get_settings();
        const auto  outputFreq   = settings.outputFiles.get_outputFrequency();
        const auto  step         = getStep();
        const auto &timeSettings = settings.timings;
        const auto  effStep      = step + timeSettings.get_startingStepCount();
        const auto  timeStep     = timeSettings.get_timeStep();

        auto &simBox       = *_get_simulationBox();
        auto &physData     = *_get_physicalData();
        auto &engineOutput = *_get_engineOutput();

        if (0 == step % outputFreq)
        {
            const auto totalSimulationTime = calculateTotalSimulationTime(
                timeStep,
                timeSettings.get_startingTime()
            );
            engineOutput.writeFrame(
                simBox,
                *_thermostat,
                effStep,
                physData,
                totalSimulationTime
            );

            // use physicalData instead of averagePhysicalData
            engineOutput.writeVirialFile(effStep, physData);
            engineOutput.writeStressFile(effStep, physData);

            engineOutput.writeBoxFile(effStep, *simBox.get_box());

            // bias file is an instantaneous snapshot of the biasing variables
            // at the current step
            if (settings.generalSettings.get_cvsActivated())
            {
                engineOutput.writeCvFile(
                    effStep,
                    totalSimulationTime,
                    *_get_biasManager()
                );
            }

            if (isHybridJobType(settings.generalSettings.get_jobType()))
            {
                engineOutput.writeHybridCenterXyzFile(
                    *_hybridConfigurator,
                    effStep
                );
            }
        }

        // NOTE:
        // stop and restart immediately time manager - maximum lost time is en
        // file writing in last step of simulation but on the other hand setup
        // is now included in total simulation time Unfortunately, setup is
        // therefore included in the first looptime output but this is not a big
        // problem - could also be a feature and not a bug
        timings::GlobalTimer::get().stopAndRestartSimulationTimer();

        auto &averagePhysData = *_get_averagePhysicalData();

        physData.set_loopTime(timings::GlobalTimer::get().calculateLoopTime());
        averagePhysData.updateAverages(physData);

        if (0 == step % outputFreq)
        {
            averagePhysData.makeAverages(static_cast<double>(outputFreq));

            const auto simTime = calculateTotalSimulationTime(
                timeStep,
                timeSettings.get_startingTime()
            );

            engineOutput
                .writeEnergyFile(effStep, averagePhysData, _get_settings());
            engineOutput
                .writeInstantEnergyFile(effStep, physData, _get_settings());
            engineOutput.getInfoOutput()
                .write(simTime, averagePhysData, _get_settings());
            engineOutput.writeMomentumFile(effStep, averagePhysData);

            averagePhysData = physicalData::PhysicalData();
        }

        physData.reset();
    }

}   // namespace engine
