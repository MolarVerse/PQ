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

#ifndef SETTINGS__THERMOSTAT_SETTINGS_HPP
#define SETTINGS__THERMOSTAT_SETTINGS_HPP

#include <cstddef>
#include <map>
#include <mstd/enum.hpp>

#include "defaults.hpp"
#include "enums/thermostat.hpp"
#include "setting.hpp"
#include "units/temperature.hpp"
#include "units/unit_types.hpp"

class ReferenceSettings;

/**
 * @class NoseHooverSettings
 *
 * @brief Stores settings specific to the Nose-Hoover thermostat
 *
 */
class NoseHooverSettings
{
   private:
    Setting<size_t, "Nose-Hoover Chain Length"> _nhChainLength{
        defaults::NH_CHAIN_LENGTH_DEFAULT
    };
    Setting<Frequency, "Nose-Hoover Coupling Frequency"> _nhCouplingFreq{
        defaults::NH_COUPLING_FREQ
    };

    Setting<std::map<size_t, Action>, "Nose-Hoover Chi Values">    _chi;
    Setting<std::map<size_t, Quantity>, "Nose-Hoover Zeta Values"> _zeta;

   public:
    SETTING_GETTER_AND_SETTER_BY_USER(_nhChainLength);
    SETTING_GETTER_AND_SETTER_BY_USER(_nhCouplingFreq);
    SETTING_GETTER_AND_SETTER_BY_USER(_chi);
    SETTING_GETTER_AND_SETTER_BY_USER(_zeta);

    [[nodiscard]] bool isChiAndZetaSet() const;
};

/**
 * @class KineticsSettings
 *
 * @brief Stores settings specific to the kinetics
 *
 */
class KineticsSettings
{
   private:
    Setting<size_t, "Temperature Ramp Frequency"> _temperatureRampFrequency{1};
    Setting<size_t, "Temperature Ramp Steps">     _temperatureRampSteps{0};
    Setting<Temperature, "Start Temperature">     _startTemperature{
        Temperature::zero()
    };
    Setting<Temperature, "End Temperature">          _endTemperature;
    Setting<Temperature, "Target Temperature">       _targetTemperature;
    Setting<TemperatureDiff, "Temperature Increase"> _temperatureIncrease{
        TemperatureDiff::zero()
    };

   public:
    void finalize(size_t numberOfSteps);

    SETTING_GETTER_AND_SETTER_BY_USER(_temperatureRampFrequency);
    SETTING_GETTER_AND_SETTER_BY_USER(_temperatureRampSteps);
    SETTING_GETTER_AND_SETTER_BY_USER(_startTemperature);
    SETTING_GETTER_AND_SETTER_BY_USER(_endTemperature);
    SETTING_GETTER_AND_SETTER_BY_USER(_targetTemperature);
    SETTING_GETTER_AND_SETTER_BY_USER(_temperatureIncrease);

    SETTING_IS_SET_BY_USER(_startTemperature);
};

/**
 * @class ThermostatSettings
 *
 * @brief static class to store settings of the thermostat
 *
 */
class ThermostatSettings
{
   private:
    Setting<ThermostatType, "Thermostat Type"> _thermostatType{
        ThermostatType::NONE
    };

    Setting<Time, "Relaxation Time"> _relaxationTime{
        defaults::BERENDSEN_THERMOSTAT_RELAX_TIME
    };
    Setting<Frequency, "Friction"> _friction{
        defaults::LANGEVIN_THERMOSTAT_FRICTION
    };

   public:
    void finalize(ReferenceSettings& referenceSettings);

    SETTING_GETTER_AND_SETTER_BY_USER(_thermostatType);
    SETTING_GETTER_AND_SETTER_BY_USER(_relaxationTime);
    SETTING_GETTER_AND_SETTER_BY_USER(_friction);
};

#endif   // SETTINGS__THERMOSTAT_SETTINGS_HPP
