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

#ifndef SETUP__THERMOSTAT_SETUP_HPP
#define SETUP__THERMOSTAT_SETUP_HPP

#include <memory>
#include <mstd/types.hpp>
namespace thermostat
{
    class Thermostat;   // forward declaration
}   // namespace thermostat

struct Settings;

namespace setup
{
    void setupThermostat(
        const Settings                          &settings,
        std::unique_ptr<thermostat::Thermostat> &thermostat
    );

    /**
     * @class ThermostatSetup
     *
     * @brief this class setups up the thermostat for the simulation
     *
     */
    class ThermostatSetup
    {
       private:
        mstd::ConstRef<Settings> _settings;

       public:
        explicit ThermostatSetup(const Settings &settings);

        void setup(std::unique_ptr<thermostat::Thermostat> &thermostat);

        [[nodiscard]]
        std::unique_ptr<thermostat::Thermostat> setupBerendsenThermostat();
        [[nodiscard]]
        std::unique_ptr<thermostat::Thermostat> setupLangevinThermostat();
        [[nodiscard]]
        std::unique_ptr<thermostat::Thermostat> setupNoseHooverThermostat();
        [[nodiscard]]
        std::unique_ptr<thermostat::Thermostat> setupNoseHooverMTKThermostat();
        [[nodiscard]]
        std::unique_ptr<
            thermostat::Thermostat> setupVelocityRescalingThermostat();

        void writeSetupInfo() const;
        void writeBerendsenInfo() const;
        void writeVelocityRescalingInfo() const;
        void writeLangevinInfo() const;
        void writeNoseHooverInfo() const;
        void writeTemperatureRampInfo() const;
    };

}   // namespace setup

#endif   // SETUP__THERMOSTAT_SETUP_HPP
