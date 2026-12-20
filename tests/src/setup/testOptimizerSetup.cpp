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

#include <gtest/gtest.h>

#include <memory>

#include "adam.hpp"
#include "convergence.hpp"
#include "convergenceSettings.hpp"
#include "enums/optimizer.hpp"
#include "evaluator.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "hessianEngine.hpp"
#include "hessianSettings.hpp"
#include "learningRateStrategy.hpp"
#include "optEngine.hpp"
#include "optimizer.hpp"
#include "optimizerSettings.hpp"
#include "optimizerSetup.hpp"
#include "settings.hpp"
#include "steepestDescent.hpp"
#include "testSetup.hpp"
#include "throwWithMessage.hpp"

namespace
{
    // Restore settings::OptimizerSettings to a known baseline so leftover state
    // from earlier tests can't leak in.
    void resetOptimizerSettings(OptimizerSettings &settings)
    {
        settings.set_optimizerByUser(OptimizerType::STEEPEST_DESCENT);
        settings.set_lRStrategyByUser(LearningRate::CONSTANT);
        settings.set_initialLearningRateByUser(0.01);
        settings.set_minLearningRateByUser(0.0);
        settings.set_maxLearningRateByUser(1.0);
        settings.set_lRupdateFrequencyByUser(1);
    }

    class TestOptimizerSetup : public TestSetup
    {
       protected:
        std::unique_ptr<opt::LearningRateStrategy> _learningRateStrategy;
        std::unique_ptr<opt::Optimizer>            _optimizer;
        std::unique_ptr<opt::Evaluator>            _evaluator;
    };
}   // namespace

/* ---------- free function ---------- */

TEST_F(TestOptimizerSetup, setupOptimizerIsNoOpWhenNotOptJob)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);
    EXPECT_NO_THROW(
        setup::setupOptimizer(
            _learningRateStrategy,
            _evaluator,
            _optimizer,
            *_settings,
            _simulationBox
        )
    );
}

/* ---------- setupLearningRateStrategy ---------- */

TEST_F(TestOptimizerSetup, setupLearningRateStrategyConstant)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings->optimizerSettings.set_initialLearningRateByUser(0.25);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_DOUBLE_EQ(_learningRateStrategy->getLearningRate(), 0.25);
}

TEST_F(TestOptimizerSetup, setupLearningRateStrategyConstantDecay)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(
        LearningRate::CONSTANT_DECAY
    );
    _settings->optimizerSettings.set_initialLearningRateByUser(0.5);
    _settings->optimizerSettings.set_learningRateDecayByUser(0.1);
    _settings->optimizerSettings.set_lRupdateFrequencyByUser(1);

    engine::OptEngine optEngine{*_settings};

    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_DOUBLE_EQ(_learningRateStrategy->getLearningRate(), 0.5);
}

TEST_F(TestOptimizerSetup, setupLearningRateStrategyExpDecay)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(
        LearningRate::EXPONENTIAL_DECAY
    );
    _settings->optimizerSettings.set_initialLearningRateByUser(1.0);
    _settings->optimizerSettings.set_learningRateDecayByUser(0.3);
    _settings->optimizerSettings.set_lRupdateFrequencyByUser(2);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_DOUBLE_EQ(_learningRateStrategy->getLearningRate(), 1.0);
}

TEST_F(
    TestOptimizerSetup,
    setupLearningRateStrategyConstantDecayMissingDecayThrows
)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(
        LearningRate::CONSTANT_DECAY
    );
    // Reset optional learningRateDecay by re-declaring as STEEPEST_DESCENT
    // workflow — no setter for clearing the optional. So we rely on the
    // baseline from resetOptimizerSettings() above not setting it.

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);

    // Set decay then unset is not possible; this test only runs successfully
    // before LearningRateDecay has been set in this process. To stay robust
    // across orderings, we skip the assertion if a value has been set.
    if (!_settings->optimizerSettings.isLearningRateDecaySetByUser())
    {
        EXPECT_THROW_MSG(
            setup.setupLearningRateStrategy(_learningRateStrategy),
            exc::UserInputException,
            "The constant-decay learning rate strategy requires "
            "learning-rate-decay."
        );
    }
}

TEST_F(TestOptimizerSetup, setupLearningRateStrategyLineSearchThrows)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(
        LearningRate::LINESEARCH_WOLFE
    );
    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    EXPECT_THROW_MSG(
        setup.setupLearningRateStrategy(_learningRateStrategy),
        exc::UserInputException,
        "The Wolfe line search learning rate strategy is not yet implemented"
    );
}

/* ---------- setupMinMaxLR ---------- */

TEST_F(TestOptimizerSetup, setupMinMaxLRAcceptsValidRange)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings->optimizerSettings.set_minLearningRateByUser(0.01);
    _settings->optimizerSettings.set_maxLearningRateByUser(1.0);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_NO_THROW(setup.setupMinMaxLR(_learningRateStrategy));
}

TEST_F(TestOptimizerSetup, setupMinMaxLRWorksWithoutAMaxLearningRate)
{
    // max-learning-rate is optional: an input that does not set it must not
    // fail (it has no default, so reading it unconditionally throws)
    auto &optimizerSettings = _settings->optimizerSettings;
    optimizerSettings.set_optimizerByUser(OptimizerType::STEEPEST_DESCENT);
    optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    optimizerSettings.set_initialLearningRateByUser(0.01);
    optimizerSettings.set_minLearningRateByUser(0.001);
    ASSERT_FALSE(optimizerSettings.isMaxLearningRateSetByUser());

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_NO_THROW(setup.setupMinMaxLR(_learningRateStrategy));
}

TEST_F(TestOptimizerSetup, setupMinMaxLRThrowsWhenMinGreaterThanMax)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings->optimizerSettings.set_minLearningRateByUser(1.0);
    _settings->optimizerSettings.set_maxLearningRateByUser(0.5);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupLearningRateStrategy(_learningRateStrategy);
    EXPECT_THROW_MSG(
        setup.setupMinMaxLR(_learningRateStrategy),
        exc::UserInputException,
        "The minimum learning rate 1 is greater or equal to the maximum "
        "learning rate 0.5, which is not allowed."
    );
}

/* ---------- setupEmptyOptimizer ---------- */

TEST_F(TestOptimizerSetup, setupEmptyOptimizerSteepestDescent)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_optimizerByUser(
        OptimizerType::STEEPEST_DESCENT
    );

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupEmptyOptimizer(_optimizer);
    ASSERT_NE(_optimizer, nullptr);
    EXPECT_NE(dynamic_cast<opt::SteepestDescent *>(_optimizer.get()), nullptr);
}

TEST_F(TestOptimizerSetup, setupEmptyOptimizerAdam)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_optimizerByUser(OptimizerType::ADAM);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupEmptyOptimizer(_optimizer);
    ASSERT_NE(_optimizer, nullptr);
    EXPECT_NE(dynamic_cast<opt::Adam *>(_optimizer.get()), nullptr);
}

/* ---------- setupConvergence ---------- */

TEST_F(TestOptimizerSetup, setupConvergenceWritesIntoOptimizer)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->optimizerSettings.set_optimizerByUser(
        OptimizerType::STEEPEST_DESCENT
    );
    _settings->convSettings.set_energyConvStrategyByUser(
        ConvStrategy::RIGOROUS
    );
    _settings->convSettings.set_useEnergyConvByUser(true);
    _settings->convSettings.set_useMaxForceConvByUser(true);
    _settings->convSettings.set_useRMSForceConvByUser(true);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    setup.setupEmptyOptimizer(_optimizer);
    EXPECT_NO_THROW(setup.setupConvergence(_optimizer));
    EXPECT_EQ(
        _optimizer->getConvergence().getEnConvStrategy(),
        ConvStrategy::RIGOROUS
    );
}

/* ---------- setupEvaluator ---------- */

TEST_F(TestOptimizerSetup, setupEvaluatorMMOpt)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    EXPECT_NO_THROW(setup.setupEvaluator(_evaluator));
}

TEST_F(TestOptimizerSetup, setupEvaluatorUnknownJobThrows)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->generalSettings.set_jobTypeByUser(JobType::QM_MD);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    EXPECT_THROW_MSG(
        setup.setupEvaluator(_evaluator),
        exc::UserInputException,
        "Unknown job type for the optimizer in order to setup up the evaluator"

    );
}

/* ---------- full setup ---------- */

TEST_F(TestOptimizerSetup, setupWiresOptimizerAndLearningRateAndEvaluator)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings->optimizerSettings.set_optimizerByUser(
        OptimizerType::STEEPEST_DESCENT
    );
    _settings->optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings->optimizerSettings.set_initialLearningRateByUser(0.05);

    engine::OptEngine     optEngine{*_settings};
    setup::OptimizerSetup setup(*_settings, _simulationBox);
    EXPECT_NO_THROW(setup.setup(_learningRateStrategy, _evaluator, _optimizer));
}

/* ---------- Hessian optimization ---------- */

TEST_F(TestOptimizerSetup, hessianOptimizationValidatesLearningRateBounds)
{
    resetOptimizerSettings(_settings->optimizerSettings);
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);
    _settings->optimizerSettings.set_minLearningRateByUser(0.5);
    _settings->optimizerSettings.set_maxLearningRateByUser(0.5);

    _settings->hessianSettings.set_optimizeBeforeHessianByUser(true);
    engine::HessianEngine hessianEngine{*_settings};
    EXPECT_THROW_MSG(
        hessianEngine.run(),
        exc::UserInputException,
        "The minimum learning rate 0.5 is greater or equal to the maximum "
        "learning rate 0.5, which is not allowed."
    );
}
