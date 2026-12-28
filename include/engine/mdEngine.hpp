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

#ifndef ENGINE__MD_ENGINE_HPP
#define ENGINE__MD_ENGINE_HPP

#include "engine.hpp"

namespace kinetics
{
    class Kinetics;
    class ResetKinetics;
}   // namespace kinetics

namespace configurator
{
    class HybridConfigurator;
}   // namespace configurator

namespace integrator
{
    class Integrator;
}   // namespace integrator

namespace thermostat
{
    class Thermostat;
}   // namespace thermostat

namespace manostat
{
    class Manostat;
}   // namespace manostat

namespace engine
{
    /**
     * @brief Data structure for MD engine components
     *
     * @details This struct holds unique pointers to various components required
     * for molecular dynamics simulations, including kinetics, hybrid
     * configurator, integrator, thermostat, and manostat.
     */
    struct MDEngineData
    {
        std::unique_ptr<integrator::Integrator> integrator;
        std::unique_ptr<thermostat::Thermostat> thermostat;
        std::unique_ptr<manostat::Manostat>     manostat;

        explicit MDEngineData(const Settings &settings);
        ~MDEngineData();
    };

    /**
     * @brief Molecular dynamics engine
     *
     * @details This engine is used to perform molecular dynamics simulations.
     */
    class MDEngine : public Engine
    {
       private:
        std::unique_ptr<kinetics::ResetKinetics>          _resetKinetics;
        std::unique_ptr<kinetics::Kinetics>               _kinetics;
        std::unique_ptr<configurator::HybridConfigurator> _hybridConfigurator;

        std::unique_ptr<integrator::Integrator> _integrator;
        std::unique_ptr<thermostat::Thermostat> _thermostat;
        std::unique_ptr<manostat::Manostat>     _manostat;

       public:
        explicit MDEngine(
            const Settings &settings,
            EngineData     &engineData,
            MDEngineData   &mdEngineData
        );
        ~MDEngine() override;

        void run() override;
        void writeOutput(
            JobType                   jobType,
            const OutputFileSettings &outputSettings
        ) override;
        void writeOutput(
            JobType                   jobType,
            const OutputFileSettings &outputSettings,
            const Time               &timeStep,
            size_t                    startingStepCount
        );
        virtual void takeStep();

        void takeStepBeforeForces();
        void takeStepAfterForces();

        void         calculateForcesWrapper();
        virtual void calculateForces() = 0;

        /***************************
         * standard getter methods *
         ***************************/

       protected:
        INTERNAL_GETTER(_integrator);
        INTERNAL_GETTER(_thermostat);
        INTERNAL_GETTER(_manostat);
        INTERNAL_GETTER(_resetKinetics);
        INTERNAL_GETTER(_kinetics);
        INTERNAL_GETTER(_hybridConfigurator);
    };
}   // namespace engine

#endif   // ENGINE__MD_ENGINE_HPP
