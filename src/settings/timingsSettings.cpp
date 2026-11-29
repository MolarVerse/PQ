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

#include "timingsSettings.hpp"

/**
 * @brief Calculate the final simulation time
 *
 * @return Time
 */
Time TimingsSettings::calculateFinalSimulationTime() const
{
    return _startingTime.get() + _timeStep.get() * _numberOfSteps.get();
}

/**
 * @brief Calculate the simulation time of the current run
 *
 * @return Time
 */
Time TimingsSettings::calculateSimulationTimeOfRun() const
{
    return _timeStep.get() * _numberOfSteps.get();
}

/**
 * @brief check if the starting time is set
 *
 * @return true if set, false otherwise
 */
bool TimingsSettings::isStartingTimeSet() const
{
    return _startingTime.isSetBySomeone();
}
