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

#include "thermostatSettings.hpp"

#include "referenceSettings.hpp"

/**
 * @brief finalize the thermostat settings by checking if all required
 * temperatures are set
 *
 * @param referenceSettings
 */
void ThermostatSettings::finalize(ReferenceSettings& referenceSettings)
{
    switch (_thermostatType.get())
    {
        case ThermostatType::BERENDSEN:
            referenceSettings.addReferenceFile(ReferenceFiles::BERENDSEN_FILE);
            break;
        case ThermostatType::VELOCITY_RESCALING:
            referenceSettings.addReferenceFile(
                ReferenceFiles::VELOCITY_RESCALING_FILE
            );
            break;
        case ThermostatType::LANGEVIN:
            referenceSettings.addReferenceFile(ReferenceFiles::LANGEVIN_FILE);
            break;
        case ThermostatType::NOSE_HOOVER:
        case ThermostatType::NOSE_HOOVER_MTK:
            referenceSettings.addReferenceFile(
                ReferenceFiles::NOSE_HOOVER_CHAIN_FILE
            );
            break;
        case ThermostatType::NONE: break;
    }
}

/**
 * @brief Finalize the kinetics settings by resolving dependent values
 *
 * @param numberOfSteps The total number of simulation steps
 */
void KineticsSettings::finalize(size_t numberOfSteps)
{
    if (_endTemperature.isSetByUser() && _targetTemperature.isSetByUser())
    {
        throw exc::InputFileException(
            "Both end temperature and target temperature are set by the user. "
            "Only one should be defined."
        );
    }

    // jobs without a thermostat need no temperature. Whether one is required
    // is checked by the input file reader, which knows the thermostat type.

    if (_endTemperature.isSetByUser() && !_targetTemperature.isSetByUser())
    {
        _targetTemperature.setBySystem(_endTemperature.get());
    }

    if (!_endTemperature.isSetByUser() && _targetTemperature.isSetByUser())
    {
        _endTemperature.setBySystem(_targetTemperature.get());
    }

    /*************************************************************************
     * If the start temperature is defined, the temperature ramp is enabled.
     **
     *************************************************************************/

    if (!_startTemperature.isSetByUser())
    {
        // no ramp: the target temperature is the end temperature from the start
        if (_endTemperature.isSetBySomeone())
            _startTemperature.setBySystem(_endTemperature.get());

        return;
    }

    if (!_endTemperature.isSetBySomeone())
    {
        throw exc::InputFileException(
            "A start temperature requires an end temperature or a target "
            "temperature to be defined"
        );
    }

    /*************************************************************
     * If steps is 0, set the steps to the total number of steps *
     *************************************************************/

    auto       steps             = _temperatureRampSteps.get();
    const auto useFullSimulation = steps == 0;

    if (useFullSimulation)
        steps = numberOfSteps;

    if (steps == 0)
        throw exc::InputFileException(
            "Temperature ramp requires at least one simulation step"
        );

    const auto frequency = _temperatureRampFrequency.get();

    if (frequency == 0)
        throw exc::InputFileException(
            "Temperature ramp frequency must be greater than zero"
        );

    if (useFullSimulation)
        _temperatureRampSteps.setBySystem(steps);

    /*************************************************************
     * resetting the target temperature to the start temperature *
     *************************************************************/

    const auto startTemp = _startTemperature.get();

    const auto targetTemp   = _targetTemperature.get();
    const auto tempDelta    = targetTemp - startTemp;
    const auto remainder    = steps % frequency == 0 ? 0U : 1U;
    const auto updates      = (steps / frequency) + remainder;
    const auto tempIncrease = tempDelta / static_cast<double>(updates);

    _temperatureIncrease.setBySystem(tempIncrease);
}

/**
 * @brief check if both chi and zeta are set
 *
 * @return bool
 */
bool NoseHooverSettings::isChiAndZetaSet() const
{
    return _chi.isSetBySomeone() && _zeta.isSetBySomeone();
}
