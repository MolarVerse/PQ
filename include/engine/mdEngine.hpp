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

#include "energyOutput.hpp"
#include "engine.hpp"
#include "hybridConfigurator.hpp"
#include "integrator.hpp"
#include "kinetics.hpp"
#include "manostat.hpp"
#include "outputFileSettings.hpp"
#include "resetKinetics.hpp"
#include "thermostat.hpp"

namespace engine
{
    /**
     * @brief Molecular dynamics engine
     *
     * @details This engine is used to perform molecular dynamics simulations.
     */
    class MDEngine : public Engine
    {
       private:
        std::unique_ptr<kinetics::ResetKinetics> _resetKinetics;
        kinetics::Kinetics                       _kinetics;
        configurator::HybridConfigurator         _configurator;

        std::unique_ptr<integrator::Integrator> _integrator;
        std::unique_ptr<thermostat::Thermostat> _thermostat;
        std::unique_ptr<manostat::Manostat>     _manostat;

       public:
        explicit MDEngine(const Settings &settings);
        ~MDEngine() override = default;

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

        void setIntegrator(std::unique_ptr<integrator::Integrator> integrator);
        void setThermostat(std::unique_ptr<thermostat::Thermostat> thermostat);
        void setManostat(std::unique_ptr<manostat::Manostat> manostat);

        /***************************
         * standard getter methods *
         ***************************/

       protected:
        [[nodiscard]]
        configurator::HybridConfigurator &_getHybridConfigurator();
        [[nodiscard]]
        const configurator::HybridConfigurator &_getHybridConfigurator() const;
        [[nodiscard]]
        kinetics::Kinetics &_getKinetics();
        [[nodiscard]]
        const kinetics::Kinetics &_getKinetics() const;

        INTERNAL_GETTER(_integrator);
        INTERNAL_GETTER(_thermostat);
        INTERNAL_GETTER(_manostat);
        INTERNAL_GETTER(_resetKinetics);
    };
}   // namespace engine

#endif   // ENGINE__MD_ENGINE_HPP
