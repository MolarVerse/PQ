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

#include "noseHooverMTKThermostat.hpp"

#include <cmath>
#include <cstddef>
#include <mstd/units.hpp>
#include <vector>

#include "globalTimer.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "thermostatSettings.hpp"
#include "units/units.hpp"

namespace thermostat
{

    /**
     * @brief construct the MTK Nose-Hoover chain thermostat
     *
     * @param nhSettings Reference to the NoseHooverSettings object containing
     * the Nose-Hoover chain parameters such as chi, zeta, and coupling
     * frequency.
     */
    NoseHooverMTKThermostat::NoseHooverMTKThermostat(
        const NoseHooverSettings &nhSettings
    )
        : NoseHooverChainThermostat(nhSettings)
    {
    }

    /**
     * @brief propagates the chain for the first half of the time step and
     * scales the velocities
     *
     * @param simulationBox simulation box
     * @param physicalData physical data
     * @param targetTemperature target temperature
     * @param timeStep time step
     */
    void NoseHooverMTKThermostat::applyThermostatHalfStep(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &timeStep
    )
    {
        auto _ = scopedTimer(TimerId::Thermostat, "Nose-Hoover - Half Step");

        _requireCoupling(simulationBox, targetTemperature);

        _propagateChain(
            simulationBox,
            physicalData,
            targetTemperature,
            0.5 * timeStep
        );
    }

    /**
     * @brief propagates the chain for the second half of the time step,
     * scales the velocities and stores the chain energies
     *
     * @param simulationBox simulation box
     * @param physicalData physical data
     * @param targetTemperature target temperature
     * @param timeStep time step
     */
    void NoseHooverMTKThermostat::applyThermostat(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &timeStep
    )
    {
        auto _ = scopedTimer(TimerId::Thermostat, "Nose-Hoover - Velocities");

        _requireCoupling(simulationBox, targetTemperature);

        _propagateChain(
            simulationBox,
            physicalData,
            targetTemperature,
            0.5 * timeStep
        );

        physicalData.calculateTemperature(simulationBox);
        set_temperature(physicalData.get_temperature());

        _storeChainEnergies(simulationBox, physicalData, targetTemperature);
    }

    /**
     * @brief propagates the chain over half a time step and scales the
     * velocities
     *
     * @details Martyna-Tuckerman-Klein Trotter update with three
     * Suzuki-Yoshida sub-steps (Mol. Phys. 87, 1117 (1996)). The chain
     * momenta chi couple through exponential factors and the velocities are
     * scaled, so a large time step or a large distance to the target
     * temperature cannot make the update diverge. The masses are
     * N_f kT / omega^2 for the first link and kT / omega^2 for the others.
     *
     * @param simulationBox simulation box
     * @param physicalData physical data
     * @param targetTemperature target temperature
     * @param halfStep half of the time step
     */
    void NoseHooverMTKThermostat::_propagateChain(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &halfStep
    )
    {
        physicalData.calculateTemperature(simulationBox);

        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.get_degreesOfFreedom());
        const auto thermalEnergyTarget =
            targetTemperature.quantity_from_zero() * gas_constant;
        const auto couplingFreq        = _getNHSettings().get_nhCouplingFreq();
        const auto couplingFreqSquared = couplingFreq * couplingFreq;
        const auto linkMass      = thermalEnergyTarget / couplingFreqSquared;
        const auto firstLinkMass = degreesOfFreedom * linkMass;
        auto      &chi           = _getChiLinks();
        auto      &zeta          = _getZetaLinks();
        const auto length        = chi.size() - 1;

        EnergyPerMol kineticEnergyTwice =
            degreesOfFreedom *
            physicalData.get_temperature().quantity_from_zero() * gas_constant;

        const auto mass = [&](size_t link)
        { return link == 0 ? firstLinkMass : linkMass; };

        const auto force = [&](size_t link) -> EnergyPerMol
        {
            if (link == 0)
            {
                return kineticEnergyTwice -
                       degreesOfFreedom * thermalEnergyTarget;
            }

            return chi[link - 1] * chi[link - 1] / mass(link - 1) -
                   thermalEnergyTarget;
        };

        const auto updateLink = [&](size_t link, const Time &subStep)
        {
            const auto factor =
                mstd::exp(-0.25 * subStep * chi[link + 1] / mass(link + 1));

            chi[link] = chi[link] * factor * factor +
                        0.5 * subStep * force(link) * factor;
        };

        const double outerWeight = 1.0 / (2.0 - std::cbrt(2.0));
        const auto   weights     = std::vector<double>{
            outerWeight,
            1.0 - (2.0 * outerWeight),
            outerWeight
        };

        double velocityScale = 1.0;

        for (const auto weight : weights)
        {
            const auto subStep = weight * halfStep;

            chi[length - 1] += 0.5 * subStep * force(length - 1);

            for (size_t link = length - 1; link-- > 0;)
            {
                updateLink(link, subStep);
            }

            const auto factor   = mstd::exp(-subStep * chi[0] / mass(0));
            velocityScale      *= factor;
            kineticEnergyTwice *= factor * factor;

            for (size_t link = 0; link < length; ++link)
            {
                zeta[link] += subStep * chi[link] / mass(link);
            }

            for (size_t link = 0; link + 1 < length; ++link)
            {
                updateLink(link, subStep);
            }

            chi[length - 1] += 0.5 * subStep * force(length - 1);
        }

        for (const auto &atom : simulationBox.get_atoms())
        {
            atom->set_velocity(velocityScale * atom->get_velocity());
        }
    }

    /**
     * @brief get the ThermostatType
     *
     * @return ThermostatType
     */
    ThermostatType NoseHooverMTKThermostat::getThermostatType() const
    {
        return ThermostatType::NOSE_HOOVER_MTK;
    }

}   // namespace thermostat
