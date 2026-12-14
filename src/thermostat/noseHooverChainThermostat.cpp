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

#include "noseHooverChainThermostat.hpp"

#include <cstddef>

#include "exceptions.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "thermostatSettings.hpp"
#include "units/units.hpp"

namespace thermostat
{

    /**
     * @brief Construct a new Nose Hoover Chain Thermostat object
     *
     * @details the chain is sized from the chain length and filled with the
     * chi and zeta values of the settings, e.g. from a restart file
     *
     * @param nhSettings Reference to the NoseHooverSettings object containing
     * the Nose-Hoover chain parameters such as chi, zeta, and coupling
     * frequency.
     */
    NoseHooverChainThermostat::NoseHooverChainThermostat(
        const NoseHooverSettings &nhSettings
    )
        : _nhSettings(nhSettings)
    {
        const auto length = nhSettings.get_nhChainLength() + 1;
        _chi.reserve(length);
        _zeta.reserve(length);

        _chi.resize(length);
        _zeta.resize(length);

        if (nhSettings.isChiAndZetaSet())
        {
            for (const auto &[idx, chi] : nhSettings.get_chi())
            {
                _chi[idx] = chi;
            }

            for (const auto &[idx, zeta] : nhSettings.get_zeta())
            {
                _zeta[idx] = zeta;
            }
        }
    }

    /**
     * @brief throw if the Nose-Hoover equations divide by zero
     *
     * @details they divide by the thermal energy of the target temperature
     * and by the degrees of freedom
     *
     * @param simulationBox
     * @param targetTemperature The target temperature for the system
     *
     * @throw exc::UserInputException for a zero target temperature or zero
     * degrees of freedom
     */
    void NoseHooverChainThermostat::_requireCoupling(
        const molsys::SimulationBox &simulationBox,
        const Temperature           &targetTemperature
    )
    {
        if (targetTemperature.quantity_from_zero() <= 0.0)
        {
            throw exc::UserInputException(
                "Cannot apply the Nose-Hoover thermostat with a target "
                "temperature of zero or below."
            );
        }

        _requireDegreesOfFreedom(simulationBox, "the Nose-Hoover thermostat");
    }

    /**
     * @brief store the kinetic and friction energy of the chain
     *
     * @details the masses are N_f kT / omega^2 for the first link and
     * kT / omega^2 for the others
     *
     * @param simulationBox simulation box
     * @param physicalData physical data
     * @param targetTemperature target temperature
     */
    void NoseHooverChainThermostat::_storeChainEnergies(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        const Temperature           &targetTemperature
    ) const
    {
        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.getDegreesOfFreedom());
        const auto couplingFreq        = _nhSettings->get_nhCouplingFreq();
        const auto couplingFreqSquared = couplingFreq * couplingFreq;
        const auto thermalEnergyTarget =
            targetTemperature.quantity_from_zero() * gas_constant;

        auto energyMomentum = _chi[0] /
                              (thermalEnergyTarget * degreesOfFreedom) *
                              couplingFreqSquared * _chi[0];
        auto energyFriction = degreesOfFreedom * _zeta[0];

        for (size_t i = 1; i < _chi.size() - 1; ++i)
        {
            energyMomentum +=
                _chi[i] / thermalEnergyTarget * couplingFreqSquared * _chi[i];
            energyFriction += _zeta[i];
        }

        physicalData.set_noseHooverMomentumEnergy(energyMomentum);
        physicalData.set_noseHooverFrictionEnergy(energyFriction);
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get the chi values of the Nose-Hoover thermostat
     *
     * @details only the real chain links are returned, not the internal zero
     * boundary term
     *
     * @return std::vector<Action>
     */
    std::vector<Action> NoseHooverChainThermostat::getChi() const
    {
        return {_chi.begin(), _chi.end() - 1};
    }

    /**
     * @brief get the zeta values of the Nose-Hoover thermostat
     *
     * @details only the real chain links are returned, not the internal
     * boundary term
     *
     * @return std::vector<Quantity>
     */
    std::vector<Quantity> NoseHooverChainThermostat::getZeta() const
    {
        return {_zeta.begin(), _zeta.end() - 1};
    }

    /**
     * @brief get the Nose-Hoover settings
     *
     * @return const NoseHooverSettings&
     */
    const NoseHooverSettings &NoseHooverChainThermostat::_getNHSettings() const
    {
        return *_nhSettings;
    }

    /**
     * @brief get the chi values including the boundary term
     *
     * @return std::vector<Action>&
     */
    std::vector<Action> &NoseHooverChainThermostat::_getChiLinks()
    {
        return _chi;
    }

    /**
     * @brief get the zeta values including the boundary term
     *
     * @return std::vector<Quantity>&
     */
    std::vector<Quantity> &NoseHooverChainThermostat::_getZetaLinks()
    {
        return _zeta;
    }

}   // namespace thermostat
