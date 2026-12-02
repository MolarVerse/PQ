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

#ifndef KINETICS__RESET_KINETICS_HPP
#define KINETICS__RESET_KINETICS_HPP

#include <cstddef>
#include <mstd/types.hpp>
#include <optional>
#include <string>

#include "resetKineticsSettings.hpp"
#include "units/temperature.hpp"
#include "units/unit_types.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace kinetics
{
    /**
     * @class ResetKinetics
     *
     * @brief base class for the reset of the kinetics - represents also class
     * for no reset
     *
     */
    class ResetKinetics
    {
       private:
        mstd::ConstRef<ResetKineticsSettings> _settings;
        bool                                  _momentumDriftWarned = false;

       public:
        explicit ResetKinetics(const ResetKineticsSettings &settings);

        void reset(
            size_t step,
            physicalData::PhysicalData &,
            molsys::SimulationBox &,
            const Temperature &targetTemperature
        ) const;
        void resetForces(size_t step, molsys::SimulationBox &) const;

        [[nodiscard]] std::optional<std::string> checkMomentumDrift(
            size_t                            step,
            const physicalData::PhysicalData &physicalData,
            const molsys::SimulationBox      &simulationBox
        );

        static void resetTemperature(
            molsys::SimulationBox &,
            const Temperature &temperature,
            const Temperature &targetTemperature
        );
        static void resetMomentum(
            molsys::SimulationBox &,
            const Momentum3D &momentum
        );
        static void resetAngularMomentum(
            molsys::SimulationBox &,
            const AngularMomentum3D &angularMomentum
        );

       private:
        [[nodiscard]] std::optional<std::string> _momentumDriftAdvice(
            size_t step
        ) const;
    };

}   // namespace kinetics

#endif   // KINETICS__RESET_KINETICS_HPP
