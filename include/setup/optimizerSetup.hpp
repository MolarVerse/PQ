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

#ifndef SETUP__OPTIMIZER_SETUP_HPP
#define SETUP__OPTIMIZER_SETUP_HPP

#include <mstd/types.hpp>

#include "learningRateStrategy.hpp"
#include "optimizer.hpp"

namespace engine
{
    class Engine;      // forward declaration
    class OptEngine;   // forward declaration
}   // namespace engine

struct Settings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupOptimizer(
        engine::Engine &,
        const Settings &,
        const molsys::SimulationBox &
    );

    /**
     * @class OptimizerSetup
     *
     * @brief Setup optimizer
     *
     */
    class OptimizerSetup
    {
       private:
        engine::OptEngine                    &_optEngine;
        mstd::ConstRef<Settings>              _settings;
        mstd::ConstRef<molsys::SimulationBox> _simulationBox;

       public:
        explicit OptimizerSetup(
            engine::OptEngine           &optEngine,
            const Settings              &settings,
            const molsys::SimulationBox &simulationBox
        );

        void setup();
        void writeSetupInfo() const;

        void setupConvergence(std::shared_ptr<opt::Optimizer> &) const;
        void setupMinMaxLR(std::shared_ptr<opt::LearningRateStrategy> &) const;

        [[nodiscard]]
        std::shared_ptr<opt::Optimizer> setupEmptyOptimizer();
        [[nodiscard]]
        std::shared_ptr<opt::LearningRateStrategy> setupLearningRateStrategy(
        ) const;
        [[nodiscard]]
        std::shared_ptr<opt::Evaluator> setupEvaluator();
    };

}   // namespace setup

#endif   // SETUP__OPTIMIZER_SETUP_HPP
