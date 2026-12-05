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

#ifndef SETTINGS__CONSTRAINT_SETTINGS_HPP
#define SETTINGS__CONSTRAINT_SETTINGS_HPP

#include <cstddef>
#include <mstd/enum.hpp>

#include "enums/jobtype.hpp"
#include "setting.hpp"
#include "units/unit_types.hpp"

class ReferenceSettings;
class WaterModelSettings;

/**
 * @class ConstraintSettings
 *
 * @brief static class to store settings of the constraints
 *
 */
class ConstraintSettings
{
   private:
    Setting<bool, "Shake Active">                _shakeActive;
    Setting<bool, "MShake Active">               _mShakeActive;
    Setting<bool, "Distance Constraints Active"> _distanceConstsActive;

    Setting<size_t, "Shake Max Iter">  _shakeMaxIter;
    Setting<size_t, "Rattle Max Iter"> _rattleMaxIter;
    Setting<size_t, "MShake Max Iter"> _mshakeMaxIter;

    Setting<double, "Shake Tolerance">       _shakeTolerance;
    Setting<MassPerTime, "Rattle Tolerance"> _rattleTolerance;
    Setting<double, "MShake Tolerance">      _mshakeTolerance;

    Setting<Time, "Opt Rattle Time Step"> _optRattleTimeStep;

   public:
    ConstraintSettings();

    void finalize(
        ReferenceSettings&        referenceSettings,
        const WaterModelSettings& waterModelSettings,
        JobType                   jobType
    );

    SETTING_GETTER_AND_SETTER_BY_USER(_shakeMaxIter);
    SETTING_GETTER_AND_SETTER_BY_USER(_rattleMaxIter);
    SETTING_GETTER_AND_SETTER_BY_USER(_mshakeMaxIter);
    SETTING_GETTER_AND_SETTER_BY_USER(_shakeTolerance);
    SETTING_GETTER_AND_SETTER_BY_USER(_rattleTolerance);
    SETTING_GETTER_AND_SETTER_BY_USER(_mshakeTolerance);
    SETTING_GETTER_AND_SETTER_BY_USER(_optRattleTimeStep);

    void activateShakeForWaterModel();

    [[nodiscard]]
    bool isActive() const;

    [[nodiscard]]
    bool isShakeLikeActive() const;

    [[nodiscard]]
    bool isShakeSetBySystem() const;

    /*****************************
     * standard activate methods *
     *****************************/

    void activateShakeByUser();
    void deactivateShakeByUser();
    void activateMShakeByUser();
    void deactivateMShakeByUser();
    void activateDistanceConstraintsByUser();
    void deactivateDistanceConstraintsByUser();

    /***************************
     * standard getter methods *
     ***************************/

    [[nodiscard]] bool isShakeActivated() const;
    [[nodiscard]] bool isMShakeActivated() const;
    [[nodiscard]] bool isDistanceConstraintsActivated() const;
};

#endif   // SETTINGS__CONSTRAINT_SETTINGS_HPP
