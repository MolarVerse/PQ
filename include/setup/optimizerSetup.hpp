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

struct Settings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace opt
{
    class Optimizer;              // forward declaration
    class LearningRateStrategy;   // forward declaration
    class Evaluator;              // forward declaration
}   // namespace opt

namespace setup
{
    void setupOptimizer(
        std::unique_ptr<opt::LearningRateStrategy> &,
        std::unique_ptr<opt::Evaluator> &,
        std::unique_ptr<opt::Optimizer> &,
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
        mstd::ConstRef<Settings>              _settings;
        mstd::ConstRef<molsys::SimulationBox> _simulationBox;

       public:
        explicit OptimizerSetup(
            const Settings              &settings,
            const molsys::SimulationBox &simulationBox
        );

        void setup(
            std::unique_ptr<opt::LearningRateStrategy> &learningRateStrategy,
            std::unique_ptr<opt::Evaluator>            &evaluator,
            std::unique_ptr<opt::Optimizer>            &optimizer
        ) const;
        void writeSetupInfo(
            const std::unique_ptr<opt::Optimizer> &optimizer
        ) const;

        void setupConvergence(std::unique_ptr<opt::Optimizer> &) const;
        void setupMinMaxLR(std::unique_ptr<opt::LearningRateStrategy> &) const;

        void setupLearningRateStrategy(
            std::unique_ptr<opt::LearningRateStrategy> &learningRateStrategy
        ) const;
        void setupEmptyOptimizer(
            std::unique_ptr<opt::Optimizer> &optimizer
        ) const;
        void setupEvaluator(std::unique_ptr<opt::Evaluator> &evaluator) const;
    };

}   // namespace setup

#endif   // SETUP__OPTIMIZER_SETUP_HPP
