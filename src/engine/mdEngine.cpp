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
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "hybridConfigurator.hpp"
#include "interrupt.hpp"
#include "logOutput.hpp"
#include "manostatFactory.hpp"
#include "outputFileSettings.hpp"
#include "simulationBox.hpp"
#include "terminalProgressBar.hpp"
#include "timingsSettings.hpp"
#include "velocityVerlet.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

namespace engine
{

    /**
     * @brief Constructor for MDEngine
     *
     * @details This constructor initializes the MDEngine with default settings.
     */
    MDEngine::MDEngine(const Settings &settings)
        : Engine(settings),
          _resetKinetics(settings.resetKinetics),
          _kinetics(settings.kinetics),
          _configurator(settings.hybridSettings),
          _integrator(std::make_unique<integrator::VelocityVerlet>()),
          _thermostat(std::make_unique<thermostat::Thermostat>()),
          _manostat(
              manostat::ManostatFactory::createManostat(
                  settings.manostatSettings,
                  settings.generalSettings
              )
          )
    {
    }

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

        const auto nSteps = getSettings().timings.get_numberOfSteps();
        utilities::TerminalProgressBar bar(static_cast<int>(nSteps));
        const auto &outputFileSettings = getSettings().outputFiles;
        const auto  jobType = getSettings().generalSettings.get_jobType();

        for (; getStep() <= nSteps; _setStep(getStep() + 1))
        {
            utilities::throwIfInterrupted();

            bar.update();
            takeStep();

            writeOutput(jobType, outputFileSettings);
            deleteTmpFiles();
        }

        getEngineOutput().waitForFrames();

        timings::GlobalTimer::get().stopSimulationTimer();

        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

#ifdef WITH_MPI
        if (mpi::MPI::isRoot())
#endif
        {
            getEngineOutput().writeReferencesFile();

            getEngineOutput().writeTimingsFile();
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
        const auto &timeStep = getSettings().timings.get_timeStep();
        _thermostat->applyThermostatHalfStep(
            simBox,
            *_get_physicalData(),
            _kinetics.getCurrentTargetTemperature(),
            timeStep
        );

        if (getSettings().constraintSettings.isMShakeActivated())
            simBox.updateOldPositions();

        _integrator->firstStep(simBox, timeStep);

        get_constraints().applyShake(simBox, timeStep);
    }

    /**
     * @brief MD Loop after force calculation.
     *
     */
    void MDEngine::takeStepAfterForces()
    {
        auto &simBox   = *_get_simulationBox();
        auto &physData = *_get_physicalData();

        _resetKinetics.resetForces(getStep(), simBox);

        const auto &timingsSettings = getSettings().timings;
        const auto &timeStep        = timingsSettings.get_timeStep();

        get_constraints().applyDistanceConstraints(
            simBox,
            physData,
            calculateTotalSimulationTime(
                timeStep,
                timingsSettings.get_startingTime()
            )
        );

        get_constraints().calculateConstraintBondRefs(simBox);

        const auto jobType = getSettings().generalSettings.get_jobType();
        if (!isHybridJobType(jobType))
        {
            const auto virial = virial::intraMolecularVirialCorrection(
                simBox,
                getSettings().manostatSettings
            );
            physData.addVirial(virial);
        }

        _thermostat->applyThermostatOnForces(
            simBox,
            _kinetics.getCurrentTargetTemperature()
        );

        _integrator->secondStep(*_get_simulationBox(), timeStep);

        get_constraints().applyRattle(*_get_simulationBox());

        _thermostat->applyThermostat(
            simBox,
            physData,
            _kinetics.getCurrentTargetTemperature(),
            timeStep
        );

        physData.calculateKinetics(simBox);

        const auto &currentTargetTemperature =
            _kinetics.getCurrentTargetTemperature();

        _manostat->applyManostat(
            simBox,
            physData,
            currentTargetTemperature,
            timeStep,
            getSettings().potentialSettings.get_coulombRadiusCutoff()
        );

        const auto driftWarning =
            _resetKinetics.checkMomentumDrift(getStep(), physData, simBox);

        if (driftWarning)
        {
            out::LogOutput::get().writeSetupWarning(*driftWarning, true);
        }

        _resetKinetics
            .reset(getStep(), physData, simBox, currentTargetTemperature);

        _kinetics.applyTemperatureRamping();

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
     * @brief Writes output files using the default time step.
     *
     */
    void MDEngine::writeOutput(
        JobType                   jobType,
        const OutputFileSettings &outputSettings
    )
    {
        writeOutput(
            jobType,
            outputSettings,
            getSettings().timings.get_timeStep(),
            getSettings().timings.get_startingStepCount()
        );
    }

    /**
     * @brief Writes output files.
     *
     * @details output files are written if the step is a multiple of the output
     * frequency.
     *
     */
    void MDEngine::writeOutput(
        JobType                   jobType,
        const OutputFileSettings &outputSettings,
        const Time               &timeStep,
        size_t                    startingStepCount
    )
    {
        const auto outputFreq = outputSettings.get_outputFrequency();
        const auto effStep    = getStep() + startingStepCount;

        auto &simBox   = *_get_simulationBox();
        auto &physData = *_get_physicalData();

        if (0 == getStep() % outputFreq)
        {
            getEngineOutput().writeFrame(
                simBox,
                *_thermostat,
                effStep,
                physData.getPotentialEnergy(),
                calculateTotalSimulationTime(
                    timeStep,
                    getSettings().timings.get_startingTime()
                )
            );

            getEngineOutput().writeVirialFile(
                effStep,
                physData
            );   // use physicalData instead of averagePhysicalData

            getEngineOutput().writeStressFile(
                effStep,
                physData
            );   // use physicalData instead of averagePhysicalData

            getEngineOutput().writeBoxFile(effStep, simBox.getBox());

            if (isHybridJobType(jobType))
            {
                getEngineOutput().writeHybridCenterXyzFile(
                    _configurator,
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

        if (0 == getStep() % outputFreq)
        {
            averagePhysData.makeAverages(static_cast<double>(outputFreq));

            const auto simTime = calculateTotalSimulationTime(
                timeStep,
                getSettings().timings.get_startingTime()
            );

            getEngineOutput()
                .writeEnergyFile(effStep, averagePhysData, getSettings());
            getEngineOutput()
                .writeInstantEnergyFile(effStep, physData, getSettings());
            getEngineOutput().getInfoOutput().write(
                simTime,
                averagePhysData,
                getSettings()
            );
            getEngineOutput().writeMomentumFile(effStep, averagePhysData);

            if (getSettings().generalSettings.get_cvsActivated())
            {
                getEngineOutput()
                    .writeCvFile(effStep, simTime, getBiasManager());
            }

            averagePhysData = physicalData::PhysicalData();
        }

        physData.reset();
    }

    /**
     * @brief get the reference to the reset kinetics
     *
     * @return kinetics::ResetKinetics&
     */
    kinetics::ResetKinetics &MDEngine::getResetKinetics()
    {
        return _resetKinetics;
    }

    /**
     * @brief get the reference to the manostat
     *
     * @return manostat::Manostat&
     */
    manostat::Manostat &MDEngine::getManostat() { return *_manostat; }

    /**
     * @brief get the reference to the instant energy output
     *
     * @return out::EnergyOutput&
     */
    out::EnergyOutput &MDEngine::getInstantEnergyOutput()
    {
        return getEngineOutput().getInstantEnergyOutput();
    }

    /**
     * @brief get the reference to the momentum output
     *
     * @return out::MomentumOutput&
     */
    out::MomentumOutput &MDEngine::getMomentumOutput()
    {
        return getEngineOutput().getMomentumOutput();
    }

    /**
     * @brief get the reference to the xyz hybrid center output
     *
     * @return out::TrajectoryOutput&
     */
    out::PlainTrajectoryOutput &MDEngine::getXyzHybridCenterOutput()
    {
        return getEngineOutput().getXyzHybridCenterOutput();
    }

    /**
     * @brief get the reference to the virial output
     *
     * @return out::VirialOutput&
     */
    out::VirialOutput &MDEngine::getVirialOutput()
    {
        return getEngineOutput().getVirialOutput();
    }

    /**
     * @brief get the reference to the stress output
     *
     * @return out::StressOutput&
     */
    out::StressOutput &MDEngine::getStressOutput()
    {
        return getEngineOutput().getStressOutput();
    }

    /**
     * @brief get the reference to the box file output
     *
     * @return out::BoxFileOutput&
     */
    out::BoxFileOutput &MDEngine::getBoxFileOutput()
    {
        return getEngineOutput().getBoxFileOutput();
    }

    /**
     * @brief get the reference to the ring polymer rst file output
     *
     * @return out::RingPolymerRestartFileOutput&
     */
    out::RingPolymerRestartFileOutput &MDEngine::getRingPolymerRstFileOutput()
    {
        return getEngineOutput().getRingPolymerRstFileOutput();
    }

    /**
     * @brief get the reference to the ring polymer xyz output
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &MDEngine::getRingPolymerXyzOutput()
    {
        return getEngineOutput().getRingPolymerXyzOutput();
    }

    /**
     * @brief get the reference to the ring polymer vel output
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &MDEngine::getRingPolymerVelOutput()
    {
        return getEngineOutput().getRingPolymerVelOutput();
    }

    /**
     * @brief get the reference to the ring polymer force output
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &MDEngine::getRingPolymerForceOutput()
    {
        return getEngineOutput().getRingPolymerForceOutput();
    }

    /**
     * @brief get the reference to the ring polymer charge output
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &MDEngine::getRingPolymerChargeOutput()
    {
        return getEngineOutput().getRingPolymerChargeOutput();
    }

    /**
     * @brief get the reference to the ring polymer energy output
     *
     * @return out::RingPolymerEnergyOutput&
     */
    out::RingPolymerEnergyOutput &MDEngine::getRingPolymerEnergyOutput()
    {
        return getEngineOutput().getRingPolymerEnergyOutput();
    }

    /**
     * @brief get the reference to the hybrid configurator
     *
     * @return configurator::HybridConfigurator&
     */
    configurator::HybridConfigurator &MDEngine::_getHybridConfigurator()
    {
        return _configurator;
    }

    /**
     * @brief get the reference to the hybrid configurator (const)
     *
     * @return const configurator::HybridConfigurator&
     */
    const configurator::HybridConfigurator &MDEngine::_getHybridConfigurator(
    ) const
    {
        return _configurator;
    }

    /**
     * @brief get the reference to the kinetics (const)
     *
     * @return const kinetics::Kinetics&
     */
    const kinetics::Kinetics &MDEngine::_getKinetics() const
    {
        return _kinetics;
    }

    /**
     * @brief get the reference to the kinetics
     *
     * @return kinetics::Kinetics&
     */
    kinetics::Kinetics &MDEngine::_getKinetics() { return _kinetics; }

    /**
     * @brief set the integrator for the MD engine
     *
     * @param integrator unique pointer to the integrator
     */
    void MDEngine::setIntegrator(
        std::unique_ptr<integrator::Integrator> integrator
    )
    {
        _integrator = std::move(integrator);
    }

    /**
     * @brief set the thermostat for the MD engine
     *
     * @param thermostat unique pointer to the thermostat
     */
    void MDEngine::setThermostat(
        std::unique_ptr<thermostat::Thermostat> thermostat
    )
    {
        _thermostat = std::move(thermostat);
    }

}   // namespace engine
