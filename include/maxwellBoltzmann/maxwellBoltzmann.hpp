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

#ifndef MAXWELL_BOLTZMANN__MAXWELL_BOLTZMANN_HPP
#define MAXWELL_BOLTZMANN__MAXWELL_BOLTZMANN_HPP

#include "randomNumberGenerator.hpp"
#include "units/temperature.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace maxwellBoltzmann
{
    /**
     * @class MaxwellBoltzmann
     *
     * @brief class to initialize velocities of particles with a random maxwell
     * boltzmann distribution
     *
     * _(https://www.biodiversitylibrary.org/item/53795#page/33/mode/1up)
     * _(https://www.biodiversitylibrary.org/item/20012#page/37/mode/1up)
     *
     */
    class MaxwellBoltzmann
    {
       private:
        rng::RandomNumberGenerator _rng;

       public:
        explicit MaxwellBoltzmann(const GeneralSettings &generalSettings);

        void initializeVelocities(
            molsys::SimulationBox &simulationBox,
            const Temperature     &targetTemperature
        );
    };
}   // namespace maxwellBoltzmann

#endif   // MAXWELL_BOLTZMANN__MAXWELL_BOLTZMANN_HPP
