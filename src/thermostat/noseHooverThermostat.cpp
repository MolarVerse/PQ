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

#include "noseHooverThermostat.hpp"

#include <algorithm>
#include <cstddef>

#include "globalTimer.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "thermostatSettings.hpp"
#include "units/units.hpp"

namespace thermostat
{

    /**
     * @brief Construct a new Nose Hoover Thermostat:: Nose Hoover Thermostat
     * object
     *
     * @param nhSettings Reference to the NoseHooverSettings object containing
     * the Nose-Hoover chain parameters such as chi, zeta, and coupling
     * frequency.
     */
    NoseHooverThermostat::NoseHooverThermostat(
        const NoseHooverSettings &nhSettings
    )
        : NoseHooverChainThermostat(nhSettings)
    {
    }

    /**
     * @brief applies the Nose-Hoover thermostat on the forces
     *
     * @details the Nose-Hoover thermostat is applied on the forces of the atoms
     * after force calculation
     *
     * @param simulationBox simulation box containing all atoms
     * @param targetTemperature The target temperature for the system
     */
    void NoseHooverThermostat::applyThermostatOnForces(
        molsys::SimulationBox &simulationBox,
        const Temperature     &targetTemperature
    )
    {
        auto _ = scopedTimer(TimerId::Thermostat, "Nose-Hoover - Forces");

        _requireCoupling(simulationBox, targetTemperature);

        const auto kT_target =
            targetTemperature.quantity_from_zero() * gas_constant;

        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.get_degreesOfFreedom());
        const auto couplingFreq        = _getNHSettings().get_nhCouplingFreq();
        const auto couplingFreqSquared = (couplingFreq * couplingFreq);

        auto factor = _getChiLinks()[0] * couplingFreqSquared /
                      (kT_target * degreesOfFreedom);

        auto applyNoseHoover = [factor](auto &atom)
        { atom->add_force(-factor * atom->get_velocity() * atom->get_mass()); };

        std::ranges::for_each(simulationBox.get_atoms(), applyNoseHoover);
    }

    /**
     * @brief applies the Nose-Hoover thermostat on the velocities
     *
     * @details the Nose-Hoover thermostat is applied on the velocities of the
     * atoms after velocity integration
     *
     * @param simulationBox simulation box containing all atoms
     * @param physicalData physical data
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     */
    void NoseHooverThermostat::applyThermostat(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &timeStep
    )
    {
        auto _ = scopedTimer(TimerId::Thermostat, "Nose-Hoover - Velocities");

        _requireCoupling(simulationBox, targetTemperature);

        physicalData.calculateTemperature(simulationBox);

        set_temperature(physicalData.get_temperature());

        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.get_degreesOfFreedom());

        const auto couplingFreq        = _getNHSettings().get_nhCouplingFreq();
        const auto couplingFreqSquared = couplingFreq * couplingFreq;

        const auto thermalEnergy =
            get_temperature().quantity_from_zero() * gas_constant;
        const auto thermalEnergyTarget =
            targetTemperature.quantity_from_zero() * gas_constant;

        auto &chi  = _getChiLinks();
        auto &zeta = _getZetaLinks();

        auto chiHelper =
            (thermalEnergy - thermalEnergyTarget) * degreesOfFreedom;
        chiHelper -=
            chi[0] * chi[1] / thermalEnergyTarget * couplingFreqSquared;

        chi[0] += timeStep * chiHelper;

        auto helpRatio = chi[0] / (thermalEnergyTarget * degreesOfFreedom) *
                         couplingFreqSquared;

        zeta[0]    += helpRatio * timeStep;
        auto ratio  = helpRatio * chi[0];

        auto energyMomentum = ratio;
        auto energyFriction = degreesOfFreedom * zeta[0];

        for (size_t i = 1; i < chi.size() - 1; ++i)
        {
            chiHelper  = ratio;
            chiHelper -= thermalEnergyTarget;
            chiHelper -=
                chi[i] * chi[i + 1] / thermalEnergyTarget * couplingFreqSquared;

            chi[i] += timeStep * chiHelper;

            helpRatio  = chi[i] / thermalEnergyTarget * couplingFreqSquared;
            zeta[i]   += helpRatio * timeStep;
            ratio      = helpRatio * chi[i];

            energyMomentum += ratio;
            energyFriction += zeta[i];
        }

        physicalData.set_noseHooverMomentumEnergy(energyMomentum);
        physicalData.set_noseHooverFrictionEnergy(energyFriction);
    }

    /**
     * @brief get the ThermostatType
     *
     * @return ThermostatType
     */
    ThermostatType NoseHooverThermostat::getThermostatType() const
    {
        return ThermostatType::NOSE_HOOVER;
    }

}   // namespace thermostat
