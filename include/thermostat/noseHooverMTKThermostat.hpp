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

#ifndef THERMOSTAT__NOSE_HOOVER_MTK_THERMOSTAT_HPP
#define THERMOSTAT__NOSE_HOOVER_MTK_THERMOSTAT_HPP

#include <mstd/types.hpp>
#include <vector>

#include "thermostat.hpp"

class NoseHooverSettings;

namespace thermostat
{
    /**
     * @class NoseHooverMTKThermostat
     *
     * @brief Nose-Hoover chain thermostat with the Martyna-Tuckerman-Klein
     * Trotter integration
     *
     */
    class NoseHooverMTKThermostat : public Thermostat
    {
       private:
        mstd::ConstRef<NoseHooverSettings> _nhSettings;
        // chainLength + 1 entries; the last one is a fixed zero boundary term
        // for the coupling of the last real link. It is never updated and
        // never exposed through the getters.
        std::vector<Action>   _chi{Action::zero()};
        std::vector<Quantity> _zeta{0.0};

       public:
        explicit NoseHooverMTKThermostat(const NoseHooverSettings &nhSettings);

        void applyThermostat(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            const Temperature          &targetTemperature,
            const Time                 &timeStep
        ) override;

        void applyThermostatHalfStep(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            const Temperature          &targetTemperature,
            const Time                 &timeStep
        ) override;

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] std::vector<Action>   getChi() const;
        [[nodiscard]] std::vector<Quantity> getZeta() const;

        [[nodiscard]]
        ThermostatType getThermostatType() const override;

       private:
        static void _requireCoupling(
            const molsys::SimulationBox &simulationBox,
            const Temperature           &targetTemperature
        );
        void _propagateChain(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            const Temperature          &targetTemperature,
            const Time                 &halfStep
        );
    };
}   // namespace thermostat

#endif   // THERMOSTAT__NOSE_HOOVER_MTK_THERMOSTAT_HPP
