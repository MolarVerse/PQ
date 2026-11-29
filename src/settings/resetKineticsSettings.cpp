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

#include "resetKineticsSettings.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>

#include "defaults.hpp"

/**
 * @brief Construct a new Reset Kinetics Settings object
 *
 */
ResetKineticsSettings::ResetKineticsSettings()
    : _nScale(0),
      _fScale(0),
      _nReset(0),
      _fReset(0),
      _nResetAngular(0),
      _fResetAngular(0),
      _fResetForces(0),
      _momentumWarnThreshold(defaults::MOMENTUM_WARN_THRESHOLD_DEFAULT)
{
}

/**
 * @brief Finalize the reset kinetics settings by setting default values for
 * certain fields if they are zero
 */
void ResetKineticsSettings::finalize(size_t numberOfSteps)
{
    if (_fScale.get() == 0)
        _fScale.setBySystem(numberOfSteps + 1);

    if (_fReset.get() == 0)
        _fReset.setBySystem(numberOfSteps + 1);

    if (_fResetAngular.get() == 0)
        _fResetAngular.setBySystem(numberOfSteps + 1);

    if (_fResetForces.get() == 0)
        _fResetForces.setBySystem(numberOfSteps + 1);
}

/**
 * @brief number of first steps in which nReset or nScale removes the momentum
 *
 * @return size_t
 */
size_t ResetKineticsSettings::getInitialMomentumResetSteps() const
{
    return std::max(_nReset.get(), _nScale.get());
}

/**
 * @brief smallest interval of the periodic momentum reset by fReset or fScale
 *
 * @return the interval, std::nullopt if neither is set by the user
 */
std::optional<size_t> ResetKineticsSettings::getMomentumResetInterval() const
{
    std::optional<size_t> interval;

    const auto consider = [&interval](const auto& setting)
    {
        if (setting.isSetByUser() && setting.get() > 0)
        {
            interval =
                std::min(interval.value_or(setting.get()), setting.get());
        }
    };

    consider(_fReset);
    consider(_fScale);

    return interval;
}
