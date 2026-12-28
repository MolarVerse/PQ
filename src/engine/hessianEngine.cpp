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

#include "hessianEngine.hpp"

#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

#include "adam.hpp"
#include "constant.hpp"
#include "constantDecay.hpp"
#include "constraints.hpp"
#include "convergenceSettings.hpp"
#include "engineOutput.hpp"
#include "engineUtils.hpp"
#include "enums/hessian.hpp"
#include "enums/optimizer.hpp"
#include "evaluator.hpp"
#include "exceptions.hpp"
#include "expDecay.hpp"
#include "fileInfo.hpp"
#include "frame.hpp"
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "hessianBuilder.hpp"
#include "hessianEngineDetail.hpp"
#include "hessianSettings.hpp"
#include "interrupt.hpp"
#include "logOutput.hpp"
#include "mmEvaluator.hpp"
#include "optEngine.hpp"
#include "optimizer.hpp"
#include "optimizerSettings.hpp"
#include "outputFileSettings.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "steepestDescent.hpp"
#include "terminalProgressBar.hpp"
#include "timingsSettings.hpp"
#include "units/units.hpp"

namespace engine
{

    namespace
    {
        /**
         * @brief setup the hessian builder based on user input
         *
         * @param hessianSettings
         * @return std::unique_ptr<opt::HessianBuilder>
         */
        std::unique_ptr<opt::HessianBuilder> setupHessianBuilder(
            const HessianSettings &hessianSettings
        )
        {
            return opt::makeHessianBuilder(
                hessianSettings.get_builder(),
                hessianSettings.get_displacement()
            );
        }

        /**
         * @brief setup the learning rate strategy based on user input
         *
         * @param settings
         * @return std::unique_ptr<opt::LearningRateStrategy>
         */
        std::unique_ptr<opt::LearningRateStrategy> setupLearningRateStrategy(
            const OptimizerSettings &settings
        )
        {
            const auto alpha0     = settings.get_initialLearningRate();
            const auto lrStrategy = settings.get_lRStrategy();

            settings.validateLearningRateStrategy();

            switch (lrStrategy)
            {
                using enum LearningRate;

                case CONSTANT:
                    return std::make_unique<opt::ConstantLRStrategy>(alpha0);

                case CONSTANT_DECAY:
                {
                    const auto alphaFreq = settings.get_lRupdateFrequency();

                    return std::make_unique<opt::ConstantDecayLRStrategy>(
                        alpha0,
                        settings.get_learningRateDecay(),
                        alphaFreq
                    );
                }

                case EXPONENTIAL_DECAY:
                {
                    const auto alphaFreq = settings.get_lRupdateFrequency();

                    return std::make_unique<opt::ExpDecayLR>(
                        alpha0,
                        settings.get_learningRateDecay(),
                        alphaFreq
                    );
                }

                case LINESEARCH_WOLFE: break;
            }

            throw exc::UserInputException(
                "In order to run the optimizer, you need to specify a "
                "learning rate strategy."
            );
        }

        /**
         * @brief setup the min and max learning rate for the learning rate
         * strategy
         *
         * @param learningRate
         * @param settings
         */
        void setupMinMaxLearningRate(
            std::unique_ptr<opt::LearningRateStrategy> &learningRate,
            const OptimizerSettings                    &settings
        )
        {
            const auto minLR = settings.get_minLearningRate();
            const auto maxLR = settings.getMaxLearningRate();

            settings.validateLearningRateBounds();

            learningRate->setMinLearningRate(minLR);
            learningRate->setMaxLearningRate(maxLR);
        }

        /**
         * @brief setup the convergence criteria for the optimizer
         *
         * @param optimizer
         * @param settings
         */
        void setupConvergence(
            opt::Optimizer     &optimizer,
            const ConvSettings &settings
        )
        {
            const auto energyStrategy = settings.get_energyConvStrategy();

            const auto useEnergyOptional   = settings.getUseEnergyConv();
            const auto useMaxForceOptional = settings.getUseMaxForceConv();
            const auto useRMSForceOptional = settings.getUseRMSForceConv();

            const auto absEnergy = settings.get_absEnergyConv();
            const auto relEnergy = settings.get_relEnergyConv();
            const auto maxForce  = settings.get_maxForceConv();
            const auto rmsForce  = settings.get_rmsForceConv();

            const opt::Convergence convergence(
                useEnergyOptional,
                useMaxForceOptional,
                useRMSForceOptional,
                relEnergy,
                absEnergy,
                maxForce,
                rmsForce,
                energyStrategy
            );

            optimizer.setConvergence(convergence);
        }

        /**
         * @brief write the hessian matrix to the file
         *
         * @param hessian
         * @param outputFileSettings the settings object containing output file
         * paths
         */
        void writeHessian(
            const Hessian            &hessian,
            const OutputFileSettings &outputFileSettings
        )
        {
            std::ofstream file(outputFileSettings.getFileName(HessianFile));

            if (file.fail())
                throw exc::UserInputException(
                    "Could not open Hessian file for writing."
                );

            constexpr auto precision = 16;
            file << std::scientific << std::setprecision(precision);

            for (const auto &row : hessian)
            {
                for (size_t col = 0; col < row.size(); ++col)
                {
                    if (col != 0)
                        file << ' ';

                    file << row[col].numerical_value_in(
                        kcal_per_mol / angstrom2
                    );
                }

                file << '\n';
            }
        }

        /**
         * @brief write the hessian info file
         *
         * @param hessian
         * @param hessianSettings
         * @param outputFileSettings the settings object containing output file
         */
        void writeHessianInfo(
            const Hessian            &hessian,
            const HessianSettings    &hessianSettings,
            const OutputFileSettings &outputFileSettings
        )
        {
            std::ofstream file(outputFileSettings.getFileName(HessianInfoFile));

            if (file.fail())
                throw exc::UserInputException(
                    "Could not open Hessian info file for writing."
                );

            file << "format = pq-hessian-info-v1\n";
            file << "hessian_file = "
                 << outputFileSettings.getFileName(HessianFile) << '\n';
            file << "hessian_builder = "
                 << HessianBuilderTypeMeta::toString(
                        hessianSettings.get_builder()
                    )
                 << '\n';
            file << "optimize_before_hessian = "
                 << (hessianSettings.get_optimizeBeforeHessian() ? "true"
                                                                 : "false")
                 << '\n';
            file << "hessian_displacement = "
                 << hessianSettings.get_displacement() << '\n';
            file << "hessian_definition = -dF_i/dx_j\n";
            file << "hessian_unit = kcal_mol-1_angstrom-2\n";
            file << "rows = " << hessian.size() << '\n';
            file << "columns = " << (hessian.empty() ? 0 : hessian[0].size())
                 << '\n';
        }
    }   // namespace

    /**
     * @brief Constructs a HessianEngine with the given settings.
     *
     * @param settings The settings object containing simulation parameters.
     */
    HessianEngine::HessianEngine(
        const Settings &settings,
        EngineData     &engineData
    )
        : Engine(settings, engineData),
          _physicalDataOld(std::make_unique<physicalData::PhysicalData>())
    {
    }

    HessianEngine::~HessianEngine() = default;

    /**
     * @brief Runs the Hessian engine.
     *
     * This function sets up the evaluator, optionally performs optimization
     * before Hessian calculation, builds the Hessian matrix, writes the
     * Hessian and Hessian info files, stops the simulation timer, and writes
     * the engine output files.
     */
    void HessianEngine::run()
    {
        _setupEvaluator();
        const auto &hessianSettings = _get_settings()->hessianSettings;

        if (hessianSettings.get_optimizeBeforeHessian())
        {
            _setupOptimization();
            _runOptimization();
        }

        auto builder = setupHessianBuilder(hessianSettings);

        const auto hessian = builder->build(
            *_evaluator,
            *_get_simulationBox(),
            *_get_physicalData(),
            *_get_intraNonBonded(),
            *_get_potential(),
            *_get_cellList(),
            *_get_forceField()
        );

        writeHessian(hessian, _get_settings()->outputFiles);
        writeHessianInfo(
            hessian,
            hessianSettings,
            _get_settings()->outputFiles
        );

        timings::GlobalTimer::get().stopSimulationTimer();

        auto &engineOutput = *_get_engineOutput();
        engineOutput.writeReferencesFile();
        engineOutput.writeTimingsFile();

        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

        out::LogOutput::get().writeEndedNormally(elapsedTime, true);
    }

    /**
     * @brief Writes output files for the Hessian engine.
     *
     * @param outputSettings The settings for output files.
     */
    void HessianEngine::writeOutput(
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
     * @brief Writes output files for the Hessian engine.
     *
     * @param outputSettings The settings for output files.
     * @param startingStepCount The step count from which to start writing
     * output files.
     */
    void HessianEngine::_writeOutput(
        const OutputFileSettings &outputSettings,
        size_t                    startingStepCount
    )
    {
        const auto outputFreq = outputSettings.get_outputFrequency();
        const auto effStep    = getStep() + startingStepCount;

        if (0 == getStep() % outputFreq)
        {
            const out::Frame frame{*_get_simulationBox()};

            auto &engineOutput = *_get_engineOutput();

            engineOutput.writeXyzFile(frame, effStep);
            engineOutput.writeForceFile(frame, effStep);
            engineOutput.writeOptRstFile(*_get_simulationBox(), effStep);
            engineOutput.writeOptFile(getStep(), *_optimizer);
        }

        timings::GlobalTimer::get().stopAndRestartSimulationTimer();

        auto &physicalData        = *_get_physicalData();
        auto &averagePhysicalData = *_get_averagePhysicalData();

        physicalData.set_loopTime(
            timings::GlobalTimer::get().calculateLoopTime()
        );
        averagePhysicalData.updateAverages(physicalData);

        if (0 == getStep() % outputFreq)
        {
            averagePhysicalData.makeAverages(static_cast<double>(outputFreq));

            const auto effStepDouble = static_cast<double>(effStep);

            auto &engineOutput = *_get_engineOutput();

            engineOutput
                .writeEnergyFile(effStep, averagePhysicalData, _get_settings());
            engineOutput.getInfoOutput()
                .write(effStepDouble, averagePhysicalData, _get_settings());

            averagePhysicalData = physicalData::PhysicalData();
        }

        physicalData.reset();
    }

    /**
     * @brief Sets up the evaluator for the Hessian engine based on the job type
     * specified in the settings.
     *
     */
    void HessianEngine::_setupEvaluator()
    {
        if (_get_settings()->generalSettings.get_jobType() ==
            JobType::MM_HESSIAN)
            _evaluator = std::make_unique<opt::MMEvaluator>(_get_settings());

        else
            throw exc::UserInputException(
                "Unknown job type for Hessian evaluator setup."
            );
    }

    void HessianEngine::_setupOptimization()
    {
        const auto optimizerSettings = _get_settings()->optimizerSettings;
        _learningRateStrategy = setupLearningRateStrategy(optimizerSettings);
        _setupEmptyOptimizer();

        setupConvergence(*_optimizer, _get_settings()->convSettings);
        setupMinMaxLearningRate(_learningRateStrategy, optimizerSettings);

        _writeOptimizationSetupInfo();
    }

    void HessianEngine::_runOptimization()
    {
        _converged  = false;
        _optStopped = false;

        _get_simulationBox()->updateOldPositions();
        _get_constraints()->applyShakeToPositions(*_get_simulationBox());
        _evaluateOptimization();

        const auto &outputFileSettings = _get_settings()->outputFiles;
        const auto &jobType = _get_settings()->generalSettings.get_jobType();
        writeOutput(jobType, outputFileSettings);

        const auto nSteps = _get_settings()->timings.get_numberOfSteps();

        utilities::TerminalProgressBar bar(static_cast<int>(nSteps));

        for (size_t i = 0; i < nSteps; ++i)
        {
            utilities::throwIfInterrupted();

            bar.update();

            _takeOptimizationStep();

            if (_optStopped)
            {
                break;
            }

            writeOutput(jobType, outputFileSettings);
            deleteTmpFiles();

            if (_converged)
            {
                break;
            }
        }

        OptEngine::throwOnFailure(
            _converged,
            _optStopped,
            getStep(),
            nSteps,
            _learningRateStrategy->getErrorMessages()
        );

        const auto msg =
            std::format("Optimizer converged after {} epochs.", getStep());

        out::LogOutput::get().writeInfo(msg, true);
    }

    void HessianEngine::_takeOptimizationStep()
    {
        _optimizer->update(
            _learningRateStrategy->getLearningRate(),
            getStep(),
            *_get_simulationBox()
        );
        _get_constraints()->applyShakeToPositions(*_get_simulationBox());

        _evaluateOptimization();

        _converged = _optimizer->hasConverged();

        if (!_converged)
        {
            const auto nSteps = _get_settings()->timings.get_numberOfSteps();
            _learningRateStrategy->updateLearningRate(getStep(), nSteps);

            if (!_learningRateStrategy->getErrorMessages().empty())
                _optStopped = true;

            const auto &msg = _learningRateStrategy->getWarningMessages();

            if (!msg.empty())
            {
                const auto headerMessage = std::format(
                    "Updating learning rate did raise "
                    "the following warnings in epoch {} out of {}:",
                    getStep(),
                    nSteps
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
     * @brief evaluate like mm-opt, with SHAKE, M-SHAKE and distance
     * constraints, and add the energy to the optimizer history
     */
    void HessianEngine::_evaluateOptimization()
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

    void HessianEngine::_setupEmptyOptimizer()
    {
        const auto optimizerType =
            _get_settings()->optimizerSettings.get_optimizer();

        switch (optimizerType)
        {
            using enum OptimizerType;

            case STEEPEST_DESCENT:
            {
                _optimizer = std::make_unique<opt::SteepestDescent>();
                return;
            }

            case ADAM:
            {
                const auto nAtoms = _get_simulationBox()->getNumberOfAtoms();
                _optimizer        = std::make_unique<opt::Adam>(nAtoms);
                return;
            }
        }

        throw exc::UserInputException(
            std::format(
                "Unknown optimizer type {}",
                OptimizerTypeMeta::toString(optimizerType)
            )
        );
    }

    void HessianEngine::_writeOptimizationSetupInfo()
    {
        auto &logOutput = out::LogOutput::get();
        logOutput.writeSetupInfo(
            std::format(
                "Optimize before Hessian:    {}",
                _get_settings()->hessianSettings.get_optimizeBeforeHessian()
                    ? "true"
                    : "false"
            )
        );
        logOutput.writeSetupInfo(
            std::format(
                "Optimizer:                  {}",
                OptimizerTypeMeta::toString(
                    _get_settings()->optimizerSettings.get_optimizer()
                )
            )
        );
        logOutput.writeSetupInfo(
            std::format(
                "Learning rate strategy:     {}",
                LearningRateMeta::toString(
                    _get_settings()->optimizerSettings.get_lRStrategy()
                )
            )
        );
        logOutput.writeEmptyLine();
    }

}   // namespace engine
