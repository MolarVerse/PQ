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

#ifndef THERMOSTAT__NOSE_HOOVER_CHAIN_THERMOSTAT_HPP
#define THERMOSTAT__NOSE_HOOVER_CHAIN_THERMOSTAT_HPP

#include <mstd/types.hpp>
#include <vector>

#include "thermostat.hpp"

class NoseHooverSettings;

namespace thermostat
{
    /**
     * @class NoseHooverChainThermostat
     *
     * @brief common base of the Nose-Hoover chain thermostats
     *
     * @details holds the chain momenta chi and positions zeta, checks the
     * coupling and stores the chain energies; the derived classes only
     * implement the integration scheme of the chain
     *
     */
    class NoseHooverChainThermostat : public Thermostat
    {
       private:
        mstd::ConstRef<NoseHooverSettings> _nhSettings;
        // chainLength + 1 entries; the last one is a fixed zero boundary term
        // for the coupling of the last real link. It is never updated and
        // never exposed through the getters.
        std::vector<Action>   _chi{Action::zero()};
        std::vector<Quantity> _zeta{0.0};

       public:
        explicit NoseHooverChainThermostat(
            const NoseHooverSettings &nhSettings
        );

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] std::vector<Action>   getChi() const;
        [[nodiscard]] std::vector<Quantity> getZeta() const;

       protected:
        [[nodiscard]] const NoseHooverSettings &_getNHSettings() const;
        [[nodiscard]] std::vector<Action>      &_getChiLinks();
        [[nodiscard]] std::vector<Quantity>    &_getZetaLinks();

        static void _requireCoupling(
            const molsys::SimulationBox &simulationBox,
            const Temperature           &targetTemperature
        );

        void _storeChainEnergies(
            const molsys::SimulationBox &simulationBox,
            physicalData::PhysicalData  &physicalData,
            const Temperature           &targetTemperature
        ) const;
    };

    /**
     * @brief get the Nose-Hoover settings
     *
     * @return const NoseHooverSettings&
     */
    inline const NoseHooverSettings &NoseHooverChainThermostat::_getNHSettings(
    ) const
    {
        return *_nhSettings;
    }

    /**
     * @brief get the chi values including the boundary term
     *
     * @return std::vector<Action>&
     */
    inline std::vector<Action> &NoseHooverChainThermostat::_getChiLinks()
    {
        return _chi;
    }

    /**
     * @brief get the zeta values including the boundary term
     *
     * @return std::vector<Quantity>&
     */
    inline std::vector<Quantity> &NoseHooverChainThermostat::_getZetaLinks()
    {
        return _zeta;
    }
}   // namespace thermostat

#endif   // THERMOSTAT__NOSE_HOOVER_CHAIN_THERMOSTAT_HPP
