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

#include "optEngine.hpp"

#include <format>

#include "constraints.hpp"
#include "engineOutput.hpp"
#include "engineUtils.hpp"
#include "evaluator.hpp"
#include "exceptions.hpp"
#include "frame.hpp"
#include "globalTimer.hpp"
#include "interrupt.hpp"
#include "learningRateStrategy.hpp"
#include "logOutput.hpp"
#include "optimizer.hpp"
#include "outputFileSettings.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "terminalProgressBar.hpp"
#include "timingsSettings.hpp"

namespace engine
{

    /**
     * @brief Construct an OptEngine with the given settings
     *
     * @param settings the settings to configure the engine
     */
    OptEngine::OptEngine(const Settings &settings)
        : Engine(settings),
          _optimizer(nullptr),
          _learningRateStrategy(nullptr),
          _evaluator(nullptr)
    {
    }

    OptEngine::~OptEngine() = default;

    /**
     * @brief run the optimizer
     */
    void OptEngine::run()
    {
        _get_simulationBox()->updateOldPositions();
        _get_constraints()->applyShakeToPositions(*_get_simulationBox());
        _evaluate();

        const auto nEpochs = _get_settings()->timings.get_numberOfSteps();

        const auto &outputFileSettings = _get_settings()->outputFiles;
        writeOutput(
            _get_settings()->generalSettings.get_jobType(),
            outputFileSettings
        );

        utilities::TerminalProgressBar bar(static_cast<int>(nEpochs));

        for (size_t i = 0; i < nEpochs; ++i)
        {
            utilities::throwIfInterrupted();

            bar.update();

            takeStep();

            if (_optStopped)
            {
                break;
            }

            writeOutput(
                _get_settings()->generalSettings.get_jobType(),
                outputFileSettings
            );
            deleteTmpFiles();

            if (_converged)
            {
                break;
            }
        }

        throwIfStopped(
            _optStopped,
            getStep(),
            nEpochs,
            _learningRateStrategy->getErrorMessages()
        );

        timings::GlobalTimer::get().stopSimulationTimer();

        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

        get_engineOutput()->writeTimingsFile();
        auto &logOutput = out::LogOutput::get();

        if (_converged)
        {
            const auto msg =
                std::format("Optimizer converged after {} epochs.", getStep());

            logOutput.writeInfo(msg, true);

            logOutput.writeEndedNormally(elapsedTime, true);
        }
        else
        {
            const auto msg = notConvergedMessage(nEpochs);

            logOutput.writeOptWarning(msg, true);
        }
    }

    /**
     * @brief throw if the learning rate strategy stopped the optimization
     *
     * @param optStopped whether the learning rate strategy stopped the run
     * @param step the step at which the run ended
     * @param nEpochs the maximum number of epochs
     * @param errorMessages the errors of the learning rate strategy
     *
     * @throw exc::OptException listing the errors if the run was stopped
     */
    void OptEngine::throwIfStopped(
        bool                            optStopped,
        size_t                          step,
        size_t                          nEpochs,
        const std::vector<std::string> &errorMessages
    )
    {
        if (!optStopped)
        {
            return;
        }

        auto msg = std::format(
            "Optimizer stopped after {} epochs out of {}. The following "
            "error messages were raised:\n",
            step,
            nEpochs
        );

        for (size_t i = 0; i < errorMessages.size(); ++i)
        {
            msg += std::format("{}) {}\n", i + 1, errorMessages[i]);
        }

        throw exc::OptException(msg);
    }

    /**
     * @brief throw if the optimization did not end successfully
     *
     * @param converged whether the optimizer converged
     * @param optStopped whether the learning rate strategy stopped the run
     * @param step the step at which the run ended
     * @param nEpochs the maximum number of epochs
     * @param errorMessages the errors of the learning rate strategy
     *
     * @throw exc::OptException if the run was stopped by the learning rate
     * strategy (listing its errors) or did not converge
     */
    void OptEngine::throwOnFailure(
        bool                            converged,
        bool                            optStopped,
        size_t                          step,
        size_t                          nEpochs,
        const std::vector<std::string> &errorMessages
    )
    {
        throwIfStopped(optStopped, step, nEpochs, errorMessages);

        if (!converged)
        {
            throw exc::OptException(notConvergedMessage(nEpochs));
        }
    }

    /**
     * @brief the message for a run that reached nEpochs without converging
     *
     * @param nEpochs the maximum number of epochs
     *
     * @return std::string
     */
    std::string OptEngine::notConvergedMessage(size_t nEpochs)
    {
        return std::format(
            "Optimizer did not converge after {} epochs.",
            nEpochs
        );
    }

    /**
     * @brief take a step
     */
    void OptEngine::takeStep()
    {
        _optimizer->update(
            _learningRateStrategy->getLearningRate(),
            getStep(),
            *_get_simulationBox()
        );
        _get_constraints()->applyShakeToPositions(*_get_simulationBox());

        _evaluate();

        _converged = _optimizer->hasConverged();

        if (!_converged)
        {
            const auto nEpochs = _get_settings()->timings.get_numberOfSteps();
            _learningRateStrategy->updateLearningRate(getStep(), nEpochs);

            if (!_learningRateStrategy->getErrorMessages().empty())
                _optStopped = true;

            const auto &msg = _learningRateStrategy->getWarningMessages();

            if (!msg.empty())
            {
                const auto headerMessage = std::format(
                    "Updating learning rate did raise "
                    "the following warnings in epoch {} out of {}:",
                    getStep(),
                    nEpochs
                );
                auto &logOutput = out::LogOutput::get();
                logOutput.writeOptWarning(headerMessage, true);

                for (const auto &message : msg)
                    logOutput.writeOptWarning(message, true);
            }
        }

        _setStep(getStep() + 1);
    }

    /**
     * @brief evaluate the forces and add the energy to the optimizer history
     */
    void OptEngine::_evaluate()
    {
        const auto energy = EngineUtils::evaluateOptConstrained(
            *_evaluator,
            *_get_constraints(),
            *_get_simulationBox(),
            *_get_intraNonBonded(),
            *_get_physicalData(),
            *_get_potential(),
            *_get_cellList(),
            *_get_forceField()
        );
        _optimizer->updateHistory(energy, *_get_simulationBox());
    }

    /**
     * @brief Writes output files.
     *
     * @details output files are written if the step is a multiple of the output
     * frequency.
     *
     */
    void OptEngine::writeOutput(
        JobType /*jobType*/,
        const OutputFileSettings &outputSettings
    )
    {
        _writeOutput(
            outputSettings,
            _get_settings()->timings.get_startingStepCount()
        );
    }

    /**
     * @brief Writes output files.
     *
     * @details output files are written if the step is a multiple of the output
     * frequency.
     *
     */
    void OptEngine::_writeOutput(
        const OutputFileSettings &outputSettings,
        size_t                    startingStepCount
    )
    {
        const auto outputFreq = outputSettings.get_outputFrequency();
        const auto effStep    = getStep() + startingStepCount;

        auto &simBox = *_get_simulationBox();

        if (0 == getStep() % outputFreq)
        {
            const out::Frame frame{simBox};

            get_engineOutput()->writeXyzFile(frame, effStep);
            get_engineOutput()->writeForceFile(frame, effStep);
            get_engineOutput()->writeOptRstFile(simBox, effStep);
            get_engineOutput()->writeOptFile(getStep(), *_optimizer);
        }

        // NOTE:
        // stop and restart immediately time manager - maximum lost time is en
        // file writing in last step of simulation but on the other hand setup
        // is now included in total simulation time Unfortunately, setup is
        // therefore included in the first looptime output but this is not a big
        // problem - could also be a feature and not a bug
        timings::GlobalTimer::get().stopAndRestartSimulationTimer();

        auto &physData        = *_get_physicalData();
        auto &averagePhysData = *_get_averagePhysicalData();

        physData.set_loopTime(timings::GlobalTimer::get().calculateLoopTime());
        averagePhysData.updateAverages(physData);

        if (0 == getStep() % outputFreq)
        {
            averagePhysData.makeAverages(static_cast<double>(outputFreq));

            const auto effStepDouble = static_cast<double>(effStep);

            get_engineOutput()
                ->writeEnergyFile(effStep, averagePhysData, _get_settings());
            get_engineOutput()->getInfoOutput().write(
                effStepDouble,
                averagePhysData,
                _get_settings()
            );

            averagePhysData = physicalData::PhysicalData();
        }

        physData.reset();
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief set the optimizer from a shared pointer
     *
     * @param optimizer
     */
    void OptEngine::setOptimizer(std::unique_ptr<opt::Optimizer> optimizer)
    {
        _optimizer = std::move(optimizer);
    }

    /**
     * @brief set the learning rate strategy from a shared pointer
     *
     * @param learningRateStrategy
     */
    void OptEngine::setLearningRateStrategy(
        std::unique_ptr<opt::LearningRateStrategy> learningRateStrategy
    )
    {
        _learningRateStrategy = std::move(learningRateStrategy);
    }

    /**
     * @brief set the evaluator from a unique pointer
     *
     * @param evaluator
     */
    void OptEngine::setEvaluator(std::unique_ptr<opt::Evaluator> evaluator)
    {
        _evaluator = std::move(evaluator);
    }

}   // namespace engine
