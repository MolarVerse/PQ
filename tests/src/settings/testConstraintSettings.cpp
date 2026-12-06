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

#include <gtest/gtest.h>

#include "constraintSettings.hpp"
#include "defaults.hpp"
#include "enums/jobtype.hpp"
#include "referenceSettings.hpp"
#include "units/units.hpp"
#include "waterModelSettings.hpp"

TEST(ConstraintSettingsTest, ShakeMaxIterRoundTrip)
{
    ConstraintSettings settings;
    settings.set_shakeMaxIterByUser(500U);
    EXPECT_EQ(settings.get_shakeMaxIter(), 500U);

    settings.set_shakeMaxIterByUser(1U);
    EXPECT_EQ(settings.get_shakeMaxIter(), 1U);
}

TEST(ConstraintSettingsTest, RattleMaxIterRoundTrip)
{
    ConstraintSettings settings;
    settings.set_rattleMaxIterByUser(750U);
    EXPECT_EQ(settings.get_rattleMaxIter(), 750U);
}

TEST(ConstraintSettingsTest, MShakeMaxIterRoundTrip)
{
    ConstraintSettings settings;
    settings.set_mshakeMaxIterByUser(5U);
    EXPECT_EQ(settings.get_mshakeMaxIter(), 5U);

    settings.set_mshakeMaxIterByUser(2U);
    EXPECT_EQ(settings.get_mshakeMaxIter(), 2U);
}

TEST(ConstraintSettingsTest, ShakeToleranceRoundTrip)
{
    ConstraintSettings settings;
    settings.set_shakeToleranceByUser(1.0e-4);
    EXPECT_DOUBLE_EQ(settings.get_shakeTolerance(), 1.0e-4);

    settings.set_shakeToleranceByUser(1.0e-12);
    EXPECT_DOUBLE_EQ(settings.get_shakeTolerance(), 1.0e-12);
}

TEST(ConstraintSettingsTest, RattleToleranceRoundTrip)
{
    ConstraintSettings settings;
    settings.set_rattleToleranceByUser(1.0e-6 * g_per_mol / s);
    EXPECT_EQ(settings.get_rattleTolerance(), 1.0e-6 * g_per_mol / s);
}

TEST(ConstraintSettingsTest, OptRattleTimeStepRoundTrip)
{
    ConstraintSettings settings;
    EXPECT_EQ(settings.get_optRattleTimeStep(), 1.0 * fs);

    settings.set_optRattleTimeStepByUser(0.5 * fs);
    EXPECT_EQ(settings.get_optRattleTimeStep(), 0.5 * fs);
}

TEST(ConstraintSettingsTest, MShakeToleranceRoundTrip)
{
    ConstraintSettings settings;
    settings.set_mshakeToleranceByUser(3.0e-5);
    EXPECT_DOUBLE_EQ(settings.get_mshakeTolerance(), 3.0e-5);

    settings.set_mshakeToleranceByUser(1.1e-10);
    EXPECT_DOUBLE_EQ(settings.get_mshakeTolerance(), 1.1e-10);
}

/**
 * @brief finalize() must activate shake when the configured water model
 * has a rigid geometry (e.g. SPC), even if shake was never explicitly
 * requested.
 */
TEST(ConstraintSettingsTest, FinalizeActivatesShakeForRigidWaterModel)
{
    ConstraintSettings settings;
    ASSERT_FALSE(settings.isShakeActivated());

    WaterModelSettings waterModelSettings;
    waterModelSettings.set_waterIntraModelByUser(WaterIntraModel::SPC);
    ASSERT_TRUE(waterModelSettings.getRigidWaterGeometry().has_value());

    ReferenceSettings referenceSettings;
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_TRUE(settings.isShakeActivated());
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().contains(
        ReferenceFiles::RATTLE_FILE
    ));
}

/**
 * @brief finalize() must not activate shake for a water model without a
 * rigid geometry (e.g. SPC_FW), nor add the rattle reference.
 */
TEST(ConstraintSettingsTest, FinalizeDoesNotActivateShakeForFlexibleWaterModel)
{
    ConstraintSettings settings;

    WaterModelSettings waterModelSettings;
    waterModelSettings.set_waterIntraModelByUser(WaterIntraModel::SPC_FW);
    ASSERT_FALSE(waterModelSettings.getRigidWaterGeometry().has_value());

    ReferenceSettings referenceSettings;
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_FALSE(settings.isShakeActivated());
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().empty());
}

/**
 * @brief finalize() must add the rattle reference whenever shake ends up
 * active, regardless of whether that came from an explicit
 * activateShake() call or from a rigid water model.
 */
TEST(ConstraintSettingsTest, FinalizeAddsRattleReferenceForExplicitShake)
{
    ConstraintSettings settings;
    settings.activateShakeByUser();

    WaterModelSettings waterModelSettings;

    ReferenceSettings referenceSettings;
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_TRUE(settings.isShakeActivated());
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().contains(
        ReferenceFiles::RATTLE_FILE
    ));
}

/**
 * @brief finalize() must not re-activate shake for a rigid water model if
 * the user has explicitly deactivated it - an explicit user choice always
 * takes precedence over the water-model-driven system default.
 */
TEST(ConstraintSettingsTest, FinalizeDoesNotOverrideExplicitShakeDeactivation)
{
    ConstraintSettings settings;
    settings.deactivateShakeByUser();

    WaterModelSettings waterModelSettings;
    waterModelSettings.set_waterIntraModelByUser(WaterIntraModel::SPC);
    ASSERT_TRUE(waterModelSettings.getRigidWaterGeometry().has_value());

    ReferenceSettings referenceSettings;
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_FALSE(settings.isShakeActivated());
    EXPECT_FALSE(settings.isShakeSetBySystem());
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().empty());
}

/**
 * @brief isShakeSetBySystem() must distinguish shake activated only as a
 * side effect of a rigid water model from shake activated explicitly by
 * the user, since that distinction decides whether a topology file is
 * still required (see input::topology::isNeeded()).
 */
TEST(ConstraintSettingsTest, IsShakeSetBySystemReflectsActivationSource)
{
    ConstraintSettings systemActivated;
    WaterModelSettings waterModelSettings;
    waterModelSettings.set_waterIntraModelByUser(WaterIntraModel::SPC);

    ReferenceSettings referenceSettings;
    systemActivated
        .finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_TRUE(systemActivated.isShakeActivated());
    EXPECT_TRUE(systemActivated.isShakeSetBySystem());

    ConstraintSettings userActivated;
    userActivated.activateShakeByUser();
    userActivated
        .finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_TRUE(userActivated.isShakeActivated());
    EXPECT_FALSE(userActivated.isShakeSetBySystem());
}

TEST(ConstraintSettingsTest, FinalizeSetsOptIterationDefaults)
{
    WaterModelSettings waterModelSettings;
    ReferenceSettings  referenceSettings;

    ConstraintSettings mdSettings;
    mdSettings.finalize(referenceSettings, waterModelSettings, JobType::MM_MD);

    EXPECT_EQ(mdSettings.get_shakeMaxIter(), defaults::SHAKE_MAX_ITER_DEFAULT);
    EXPECT_EQ(
        mdSettings.get_rattleMaxIter(),
        defaults::RATTLE_MAX_ITER_DEFAULT
    );

    ConstraintSettings optSettings;
    optSettings
        .finalize(referenceSettings, waterModelSettings, JobType::MM_OPT);

    EXPECT_EQ(
        optSettings.get_shakeMaxIter(),
        defaults::SHAKE_MAX_ITER_OPT_DEFAULT
    );
    EXPECT_EQ(
        optSettings.get_rattleMaxIter(),
        defaults::RATTLE_MAX_ITER_OPT_DEFAULT
    );
}

TEST(ConstraintSettingsTest, FinalizeKeepsUserIterationsInOpt)
{
    WaterModelSettings waterModelSettings;
    ReferenceSettings  referenceSettings;

    ConstraintSettings settings;
    settings.set_shakeMaxIterByUser(30U);
    settings.set_rattleMaxIterByUser(40U);
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_OPT);

    EXPECT_EQ(settings.get_shakeMaxIter(), 30U);
    EXPECT_EQ(settings.get_rattleMaxIter(), 40U);
}

TEST(ConstraintSettingsTest, FinalizeSetsOptIterationDefaultsForHessian)
{
    WaterModelSettings waterModelSettings;
    ReferenceSettings  referenceSettings;

    ConstraintSettings settings;
    settings
        .finalize(referenceSettings, waterModelSettings, JobType::MM_HESSIAN);

    EXPECT_EQ(
        settings.get_shakeMaxIter(),
        defaults::SHAKE_MAX_ITER_OPT_DEFAULT
    );
    EXPECT_EQ(
        settings.get_rattleMaxIter(),
        defaults::RATTLE_MAX_ITER_OPT_DEFAULT
    );
}
