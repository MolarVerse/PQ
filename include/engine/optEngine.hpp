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

#ifndef ENGINE__OPT_ENGINE_HPP
#define ENGINE__OPT_ENGINE_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"

namespace opt
{
    class Optimizer;
    class LearningRateStrategy;
    class Evaluator;
}   // namespace opt

namespace engine
{
    /**
     * @class OptEngine
     *
     * @brief Optimizer engine
     *
     */
    class OptEngine : public Engine
    {
       private:
        std::unique_ptr<opt::Optimizer>            _optimizer;
        std::unique_ptr<opt::LearningRateStrategy> _learningRateStrategy;
        std::unique_ptr<opt::Evaluator>            _evaluator;

        bool _converged  = false;
        bool _optStopped = false;

       public:
        explicit OptEngine(const Settings &settings);
        ~OptEngine() override;

        void run() override;
        void takeStep();
        void writeOutput(
            JobType                   jobType,
            const OutputFileSettings &outputSettings
        ) override;

        static void throwIfStopped(
            bool                            optStopped,
            size_t                          step,
            size_t                          nEpochs,
            const std::vector<std::string> &errorMessages
        );
        static void throwOnFailure(
            bool                            converged,
            bool                            optStopped,
            size_t                          step,
            size_t                          nEpochs,
            const std::vector<std::string> &errorMessages
        );

        [[nodiscard]]
        static std::string notConvergedMessage(size_t nEpochs);

        void setOptimizer(std::unique_ptr<opt::Optimizer> optimizer);
        void setLearningRateStrategy(
            std::unique_ptr<opt::LearningRateStrategy> learningRateStrategy
        );
        void setEvaluator(std::unique_ptr<opt::Evaluator> evaluator);

       private:
        void _evaluate();
        void _writeOutput(
            const OutputFileSettings &outputSettings,
            size_t                    startingStepCount
        );
    };

}   // namespace engine

#endif   // ENGINE__OPT_ENGINE_HPP
