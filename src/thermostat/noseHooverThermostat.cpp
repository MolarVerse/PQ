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
#include <cmath>
#include <cstddef>
#include <mstd/units.hpp>
#include <vector>

#include "exceptions.hpp"
#include "globalTimer.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "thermostatSettings.hpp"
#include "units.hpp"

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
        : _nhSettings(nhSettings)
    {
        const auto length = nhSettings.get_nhChainLength() + 1;
        _chi.reserve(length);
        _zeta.reserve(length);

        _chi.resize(length);
        _zeta.resize(length);

        if (nhSettings.isChiAndZetaSet())
        {
            for (const auto &[idx, chi] : nhSettings.get_chi()) _chi[idx] = chi;

            for (const auto &[idx, zeta] : nhSettings.get_zeta())
                _zeta[idx] = zeta;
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
    void NoseHooverThermostat::_requireCoupling(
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
     * @brief propagates the chain for the first half of the time step and
     * scales the velocities
     *
     * @param simulationBox simulation box
     * @param physicalData physical data
     * @param targetTemperature target temperature
     * @param timeStep time step
     */
    void NoseHooverThermostat::applyThermostatHalfStep(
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
    void NoseHooverThermostat::applyThermostat(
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
        setTemperature(physicalData.get_temperature());

        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.getDegreesOfFreedom());
        const auto thermalEnergyTarget =
            targetTemperature.quantity_from_zero() * gas_constant;
        const auto couplingFreq        = _nhSettings->get_nhCouplingFreq();
        const auto couplingFreqSquared = couplingFreq * couplingFreq;

        auto energyMomentum = _chi[0] * _chi[0] * couplingFreqSquared /
                              (thermalEnergyTarget * degreesOfFreedom);
        auto energyFriction = degreesOfFreedom * _zeta[0];

        for (size_t i = 1; i < _chi.size() - 1; ++i)
        {
            energyMomentum +=
                _chi[i] * _chi[i] * couplingFreqSquared / thermalEnergyTarget;
            energyFriction += _zeta[i];
        }

        physicalData.set_noseHooverMomentumEnergy(energyMomentum);
        physicalData.set_noseHooverFrictionEnergy(energyFriction);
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
    void NoseHooverThermostat::_propagateChain(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &halfStep
    )
    {
        physicalData.calculateTemperature(simulationBox);

        const auto degreesOfFreedom =
            static_cast<double>(simulationBox.getDegreesOfFreedom());
        const auto thermalEnergyTarget =
            targetTemperature.quantity_from_zero() * gas_constant;
        const auto couplingFreq        = _nhSettings->get_nhCouplingFreq();
        const auto couplingFreqSquared = couplingFreq * couplingFreq;
        const auto linkMass            = thermalEnergyTarget / couplingFreqSquared;
        const auto firstLinkMass       = degreesOfFreedom * linkMass;
        const auto length              = _chi.size() - 1;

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

            return _chi[link - 1] * _chi[link - 1] / mass(link - 1) -
                   thermalEnergyTarget;
        };

        const auto updateLink = [&](size_t link, const Time &subStep)
        {
            const auto factor =
                mstd::exp(-0.25 * subStep * _chi[link + 1] / mass(link + 1));

            _chi[link] = _chi[link] * factor * factor +
                         0.5 * subStep * force(link) * factor;
        };

        const double outerWeight = 1.0 / (2.0 - std::cbrt(2.0));
        const auto   weights     = std::vector<double>{
            outerWeight,
            1.0 - 2.0 * outerWeight,
            outerWeight
        };

        double velocityScale = 1.0;

        for (const auto weight : weights)
        {
            const auto subStep = weight * halfStep;

            _chi[length - 1] += 0.5 * subStep * force(length - 1);

            for (size_t link = length - 1; link-- > 0;)
            {
                updateLink(link, subStep);
            }

            const auto factor = mstd::exp(-subStep * _chi[0] / mass(0));
            velocityScale      *= factor;
            kineticEnergyTwice *= factor * factor;

            for (size_t link = 0; link < length; ++link)
            {
                _zeta[link] += subStep * _chi[link] / mass(link);
            }

            for (size_t link = 0; link + 1 < length; ++link)
            {
                updateLink(link, subStep);
            }

            _chi[length - 1] += 0.5 * subStep * force(length - 1);
        }

        for (const auto &atom : simulationBox.getAtoms())
        {
            atom->setVelocity(velocityScale * atom->getVelocity());
        }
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
    std::vector<Action> NoseHooverThermostat::getChi() const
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
    std::vector<Quantity> NoseHooverThermostat::getZeta() const
    {
        return {_zeta.begin(), _zeta.end() - 1};
    }

    /**
     * @brief get the ThermostatType
     *
     * @return ThermostatType
     */
    ThermostatType NoseHooverThermostat::get_thermostatType() const
    {
        return ThermostatType::NOSE_HOOVER;
    }

}   // namespace thermostat
