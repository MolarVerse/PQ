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

#ifndef SETTINGS__RESET_KINETICS_SETTINGS_HPP
#define SETTINGS__RESET_KINETICS_SETTINGS_HPP

#include <cstddef>
#include <optional>

#include "setting.hpp"
#include "units/unit_types.hpp"

/**
 * @class ResetKineticsSettings
 *
 * @brief  class to store settings of reset kinetics
 *
 */
class ResetKineticsSettings
{
   private:
    Setting<size_t, "Number of initial temperature scaling steps"> _nScale;
    Setting<size_t, "Frequency of temperaturescaling steps">       _fScale;
    Setting<size_t, "Number of initial momentum reset steps">      _nReset;
    Setting<size_t, "Frequency of momentum reset steps">           _fReset;
    Setting<size_t, "Number of initial angular momentum reset steps">
                                                                 _nResetAngular;
    Setting<size_t, "Frequency of angular momentum reset steps"> _fResetAngular;
    Setting<size_t, "Frequency of force reset steps">            _fResetForces;
    Setting<Percent, "Momentum warning threshold"> _momentumWarnThreshold;

   public:
    ResetKineticsSettings();

    void finalize(size_t numberOfSteps);

    [[nodiscard]] size_t                getInitialMomentumResetSteps() const;
    [[nodiscard]] std::optional<size_t> getMomentumResetInterval() const;

    SETTING_GETTER_AND_SETTER_BY_USER(_nScale);
    SETTING_GETTER_AND_SETTER_BY_USER(_fScale);
    SETTING_GETTER_AND_SETTER_BY_USER(_nReset);
    SETTING_GETTER_AND_SETTER_BY_USER(_fReset);
    SETTING_GETTER_AND_SETTER_BY_USER(_nResetAngular);
    SETTING_GETTER_AND_SETTER_BY_USER(_fResetAngular);
    SETTING_GETTER_AND_SETTER_BY_USER(_fResetForces);
    SETTING_GETTER_AND_SETTER_BY_USER(_momentumWarnThreshold);
};

#endif   // SETTINGS__RESET_KINETICS_SETTINGS_HPP
