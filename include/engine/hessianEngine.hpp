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

#ifndef ENGINE__HESSIAN_ENGINE_HPP
#define ENGINE__HESSIAN_ENGINE_HPP

#include <memory>

#include "engine.hpp"
#include "enums/jobType.hpp"

namespace opt
{
    class Optimizer;
    class LearningRateStrategy;
    class Evaluator;
}   // namespace opt

namespace engine
{
    class HessianEngine : public Engine
    {
       private:
        std::unique_ptr<physicalData::PhysicalData> _physicalDataOld;

        std::unique_ptr<opt::Optimizer>            _optimizer;
        std::unique_ptr<opt::LearningRateStrategy> _learningRateStrategy;
        std::unique_ptr<opt::Evaluator>            _evaluator;

        bool _converged  = false;
        bool _optStopped = false;

       public:
        explicit HessianEngine(
            const Settings &settings,
            EngineData     &engineData
        );
        ~HessianEngine() override;

        void run() override;
        void writeOutput(
            JobType /*jobType*/,
            const OutputFileSettings &outputSettings
        ) override;

       private:
        void _setupEvaluator();

        void _setupOptimization();
        void _runOptimization();
        void _takeOptimizationStep();
        void _evaluateOptimization();

        void _setupEmptyOptimizer();

        void _writeOptimizationSetupInfo();

        void _writeOutput(
            const OutputFileSettings &outputSettings,
            size_t                    startingStepCount
        );
    };

}   // namespace engine

#endif   // ENGINE__HESSIAN_ENGINE_HPP
