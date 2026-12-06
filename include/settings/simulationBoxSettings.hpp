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

#ifndef SETTINGS__SIMULATION_BOX_SETTINGS_HPP
#define SETTINGS__SIMULATION_BOX_SETTINGS_HPP

#include "enums/simulationBox.hpp"
#include "setting.hpp"
#include "units/unit_types.hpp"

/**
 * @brief SimulationBoxSettings
 *
 * @details class to store settings of the simulation box
 *
 */
class SimulationBoxSettings
{
   private:
    Setting<Density, "Density"> _density;

    Setting<InitVelocities, "Initialize Velocities"> _initializeVelocities;

   public:
    SimulationBoxSettings();

    SETTING_GETTER_AND_SETTER_BY_USER(_density);
    SETTING_GETTER_AND_SETTER_BY_USER(_initializeVelocities);

    SETTING_IS_SET_BY_USER(_density);
};

#endif   // SETTINGS__SIMULATION_BOX_SETTINGS_HPP
