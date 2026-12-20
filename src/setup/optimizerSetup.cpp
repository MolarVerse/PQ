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

#include "optimizerSetup.hpp"

#include <format>
#include <memory>
#include <utility>

#include "adam.hpp"
#include "constant.hpp"
#include "constantDecay.hpp"
#include "convergenceSettings.hpp"
#include "enums/convergence.hpp"
#include "expDecay.hpp"
#include "generalSettings.hpp"
#include "learningRateStrategy.hpp"
#include "logOutput.hpp"
#include "mmEvaluator.hpp"
#include "optimizerSettings.hpp"
#include "settings.hpp"
#include "steepestDescent.hpp"
#include "units/units.hpp"

namespace setup
{

    /**
     * @brief Wrapper for the optimizer setup
     *
     * @param engine
     */
    void setupOptimizer(
        std::unique_ptr<opt::LearningRateStrategy> &learningRateStrategy,
        std::unique_ptr<opt::Evaluator>            &evaluator,
        std::unique_ptr<opt::Optimizer>            &optimizer,
        const Settings                             &settings,
        const molsys::SimulationBox                &simulationBox
    )
    {
        if (!isOptJobType(settings.generalSettings.get_jobType()))
            return;

        out::LogOutput::get().writeSetup("Optimizer", true);

        OptimizerSetup optimizerSetup(settings, simulationBox);
        optimizerSetup.setup(learningRateStrategy, evaluator, optimizer);
    }

    /**
     * @brief Construct a new OptimizerSetup object
     *
     * @param optEngine
     */
    OptimizerSetup::OptimizerSetup(
        const Settings              &settings,
        const molsys::SimulationBox &simulationBox
    )
        : _settings(settings), _simulationBox(simulationBox)
    {
    }

    /**
     * @brief Setup the optimizer
     *
     */
    void OptimizerSetup::setup(
        std::unique_ptr<opt::LearningRateStrategy> &learningRateStrategy,
        std::unique_ptr<opt::Evaluator>            &evaluator,
        std::unique_ptr<opt::Optimizer>            &optimizer
    ) const
    {
        setupLearningRateStrategy(learningRateStrategy);
        setupEmptyOptimizer(optimizer);
        setupEvaluator(evaluator);

        setupConvergence(optimizer);
        setupMinMaxLR(learningRateStrategy);

        writeSetupInfo(optimizer);
    }

    /**
     * @brief Setup an empty optimizer
     *
     */
    void OptimizerSetup::setupEmptyOptimizer(
        std::unique_ptr<opt::Optimizer> &optimizer
    ) const
    {
        const auto optimizerType = _settings->optimizerSettings.get_optimizer();

        switch (optimizerType)
        {
            using enum OptimizerType;

            case STEEPEST_DESCENT:
            {
                optimizer = std::make_unique<opt::SteepestDescent>();
                break;
            }

            case ADAM:
            {
                const auto nAtoms = _simulationBox->getNumberOfAtoms();
                optimizer         = std::make_unique<opt::Adam>(nAtoms);
                break;
            }
        }

        if (!optimizer)
        {
            throw exc::UserInputException(
                std::format(
                    "Unknown optimizer type {}",
                    OptimizerTypeMeta::toString(optimizerType)
                )
            );
        }
    }

    /**
     * @brief Setup the learning rate strategy
     *
     */
    void OptimizerSetup::setupLearningRateStrategy(
        std::unique_ptr<opt::LearningRateStrategy> &learningRateStrategy
    ) const
    {
        const auto optimizerSettings = _settings->optimizerSettings;
        const auto alpha_0    = optimizerSettings.get_initialLearningRate();
        const auto lrStrategy = optimizerSettings.get_lRStrategy();

        optimizerSettings.validateLearningRateStrategy();

        switch (lrStrategy)
        {
            using enum LearningRate;

            case CONSTANT:
                learningRateStrategy =
                    std::make_unique<opt::ConstantLRStrategy>(alpha_0);
                return;

            case CONSTANT_DECAY:
            {
                const auto alphaDecayValue =
                    optimizerSettings.get_learningRateDecay();
                const auto alphaFreq =
                    optimizerSettings.get_lRupdateFrequency();

                learningRateStrategy =
                    std::make_unique<opt::ConstantDecayLRStrategy>(
                        alpha_0,
                        alphaDecayValue,
                        alphaFreq
                    );
                return;
            }

            case EXPONENTIAL_DECAY:
            {
                const auto alphaDecayValue =
                    optimizerSettings.get_learningRateDecay();
                const auto alphaFreq =
                    optimizerSettings.get_lRupdateFrequency();

                learningRateStrategy = std::make_unique<opt::ExpDecayLR>(
                    alpha_0,
                    alphaDecayValue,
                    alphaFreq
                );
                return;
            }

            case LINESEARCH_WOLFE:
                throw exc::UserInputException(
                    "Line search Wolfe learning rate strategy is not yet "
                    "implemented"
                );
        }

        std::unreachable();
    }

    /**
     * @brief setup min max learning rate
     *
     * @param lrStrategy as shared pointer reference
     */
    void OptimizerSetup::setupMinMaxLR(
        std::unique_ptr<opt::LearningRateStrategy> &lrStrategy
    ) const
    {
        const auto optimizerSettings = _settings->optimizerSettings;
        const auto minLR             = optimizerSettings.get_minLearningRate();
        const auto maxLR             = optimizerSettings.getMaxLearningRate();

        optimizerSettings.validateLearningRateBounds();

        lrStrategy->setMinLearningRate(minLR);
        lrStrategy->setMaxLearningRate(maxLR);
    }

    /**
     * @brief Setup the evaluator
     *
     */
    void OptimizerSetup::setupEvaluator(
        std::unique_ptr<opt::Evaluator> &evaluator
    ) const
    {
        if (isOptJobType(_settings->generalSettings.get_jobType()))
        {
            evaluator = std::make_unique<opt::MMEvaluator>(_settings);
        }
        else
        {
            throw exc::UserInputException(
                "Unknown job type for the optimizer in order to setup up the "
                "evaluator"
            );
        }
    }

    /**
     * @brief setup convergence
     *
     * @param optimizer as shared pointer reference
     */
    void OptimizerSetup::setupConvergence(
        std::unique_ptr<opt::Optimizer> &optimizer
    ) const
    {
        const auto &convSettings   = _settings->convSettings;
        const auto  energyStrategy = convSettings.get_energyConvStrategy();

        const auto useEnergy   = convSettings.getUseEnergyConv();
        const auto useMaxForce = convSettings.getUseMaxForceConv();
        const auto useRMSForce = convSettings.getUseRMSForceConv();

        const auto absEnergy = convSettings.get_absEnergyConv();
        const auto relEnergy = convSettings.get_relEnergyConv();
        const auto maxForce  = convSettings.get_maxForceConv();
        const auto rmsForce  = convSettings.get_rmsForceConv();

        const opt::Convergence convergence(
            useEnergy,
            useMaxForce,
            useRMSForce,
            relEnergy,
            absEnergy,
            maxForce,
            rmsForce,
            energyStrategy
        );

        optimizer->setConvergence(convergence);
    }

    /**
     * @brief write setup info
     *
     */
    void OptimizerSetup::writeSetupInfo(
        const std::unique_ptr<opt::Optimizer> &optimizer
    ) const
    {
        const auto optimizerSettings = _settings->optimizerSettings;
        const auto optimizerType     = optimizerSettings.get_optimizer();
        const auto lrStrategy        = optimizerSettings.get_lRStrategy();

        const auto &convergence  = optimizer->getConvergence();
        const auto  convStrategy = convergence.getEnConvStrategy();

        const auto isEnergyConvEnabled   = convergence.isEnergyConvEnabled();
        const auto isMaxForceConvEnabled = convergence.isMaxForceConvEnabled();
        const auto isRMSForceConvEnabled = convergence.isRMSForceConvEnabled();

        const auto relEnergyConv = convergence.getRelEnergyConvThreshold();
        const auto absEnergyConv = convergence.getAbsEnergyConvThreshold();
        const auto maxForceConv  = convergence.getAbsMaxForceConvThreshold();
        const auto rmsForceConv  = convergence.getAbsRMSForceConvThreshold();

        auto relEnergyConvStr =
            std::format("{:.2e}", relEnergyConv.numerical_value_in(one));
        auto absEnergyConvStr = std::format(
            "{:.2e}",
            absEnergyConv.numerical_value_in(kcal_per_mol)
        );
        auto maxForceConvStr = std::format(
            "{:.2e}",
            maxForceConv.numerical_value_in(kcal_per_mol / angstrom)
        );
        auto rmsForceConvStr = std::format(
            "{:.2e}",
            rmsForceConv.numerical_value_in(kcal_per_mol / angstrom)
        );

        using enum ConvStrategy;

        if (convStrategy == RELATIVE)
            absEnergyConvStr = "disabled";

        else if (convStrategy == ABSOLUTE)
            relEnergyConvStr = "disabled";

        if (!isEnergyConvEnabled)
        {
            relEnergyConvStr = "disabled";
            absEnergyConvStr = "disabled";
        }

        if (!isMaxForceConvEnabled)
            maxForceConvStr = "disabled";

        if (!isRMSForceConvEnabled)
            rmsForceConvStr = "disabled";

        const auto initialLR = optimizerSettings.get_initialLearningRate();
        const auto lrFreq    = optimizerSettings.get_lRupdateFrequency();

        using enum LearningRate;

        std::string decayLRStr;

        if (lrStrategy == CONSTANT_DECAY || lrStrategy == EXPONENTIAL_DECAY)
        {
            const auto decay = optimizerSettings.get_learningRateDecay();
            decayLRStr       = std::format("{:.2e}", decay);
        }

        const auto optMsg = std::format(
            "Optimizer:                   {}",
            OptimizerTypeMeta::toString(optimizerType)
        );

        const auto lrMsg = std::format(
            "Learning rate strategy:      {}",
            LearningRateMeta::toString(lrStrategy)
        );
        const auto initialLRMsg =
            std::format("Initial learning rate:       {:.2e}", initialLR);
        const auto lrFreqMsg =
            std::format("Learning rate update freq:   {}", lrFreq);
        const auto decayLRMsg =
            std::format("Learning rate decay factor:  {}", decayLRStr);

        const auto convStrategyMsg = std::format(
            "Convergence strategy:        {}",
            ConvStrategyMeta::toString(convStrategy)
        );
        const auto energyConvMsg =
            std::format("Relative Energy convergence: {}", relEnergyConvStr);
        const auto absEnergyMsg =
            std::format("Absolute Energy convergence: {}", absEnergyConvStr);
        const auto maxForceMsg =
            std::format("Max Force convergence:       {}", maxForceConvStr);
        const auto rmsForceMsg =
            std::format("RMS Force convergence:       {}", rmsForceConvStr);

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(optMsg);
        logOutput.writeEmptyLine();

        logOutput.writeSetupInfo(lrMsg);
        logOutput.writeSetupInfo(lrFreqMsg);
        logOutput.writeSetupInfo(initialLRMsg);
        if (!decayLRStr.empty())
            logOutput.writeSetupInfo(decayLRMsg);

        logOutput.writeEmptyLine();

        logOutput.writeSetupInfo(convStrategyMsg);
        logOutput.writeSetupInfo(energyConvMsg);
        logOutput.writeSetupInfo(absEnergyMsg);
        logOutput.writeSetupInfo(maxForceMsg);
        logOutput.writeSetupInfo(rmsForceMsg);

        logOutput.writeEmptyLine();
    }

}   // namespace setup
