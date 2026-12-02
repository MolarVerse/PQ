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

#ifndef THERMOSTAT__VELOCITY_RESCALING_THERMOSTAT_HPP
#define THERMOSTAT__VELOCITY_RESCALING_THERMOSTAT_HPP

#include <mstd/utils.hpp>

#include "randomNumberGenerator.hpp"
#include "thermostat.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace thermostat
{
    /**
     * @class VelocityRescalingThermostat
     *
     * @brief this class implements the velocity rescaling thermostat
     * and inherits from the Thermostat class
     *
     */
    class VelocityRescalingThermostat : public Thermostat
    {
       private:
        rng::RandomNumberGenerator _rng;

        Time _tau;

       public:
        explicit VelocityRescalingThermostat(
            const Time &,
            const GeneralSettings &
        );
        ~VelocityRescalingThermostat() override = default;

        void applyThermostat(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            const Temperature          &targetTemperature,
            const Time                 &timeStep
        ) override;

        void setTau(const Time &tau);

        [[nodiscard]]
        ThermostatType get_thermostatType() const override;

        [[nodiscard]] const Time &getTau() const;
    };
}   // namespace thermostat

#endif   // THERMOSTAT__VELOCITY_RESCALING_THERMOSTAT_HPP
