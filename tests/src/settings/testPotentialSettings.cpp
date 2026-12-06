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

#include "defaults.hpp"
#include "enums/jobType.hpp"
#include "enums/potential.hpp"
#include "exceptions.hpp"
#include "potentialSettings.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

/**
 * @brief tests the default values after construction
 */
TEST(TestPotentialSettings, defaults)
{
    const PotentialSettings settings;

    EXPECT_EQ(settings.get_coulombLRType(), CoulombLongRangeType::SHIFTED);
    EXPECT_EQ(settings.get_nonCoulombType(), NonCoulombType::GUFF);
    EXPECT_DOUBLE_EQ(
        settings.get_scale14Coulomb(),
        defaults::SCALE_14_COULOMB_DEFAULT
    );
    EXPECT_DOUBLE_EQ(
        settings.get_scale14VDW(),
        defaults::SCALE_14_VAN_DER_WAALS_DEFAULT
    );
    EXPECT_EQ(settings.get_wolfParameter(), defaults::WOLF_PARAM_DEFAULT);
    EXPECT_DOUBLE_EQ(
        settings.get_reactionFieldEpsilon(),
        defaults::RF_EPSILON_DEFAULT
    );
    EXPECT_EQ(
        settings.get_coulombRadiusCutoff(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
}

/**
 * @brief tests the default Coulomb config is consistent with the cutoff
 */
TEST(TestPotentialSettings, defaultCoulombConfig)
{
    const PotentialSettings settings;
    const auto&             config = settings.get_coulombConfig();
    const Distance          cutoff = defaults::COULOMB_CUT_OFF_DEFAULT;

    EXPECT_EQ(config.cutoff, cutoff);
    EXPECT_EQ(config.cutoffSquared, cutoff * cutoff);
    EXPECT_EQ(config.energyCutoff, 1 / cutoff);
    EXPECT_EQ(config.forceCutoff, 1 / (cutoff * cutoff));
    EXPECT_EQ(config.invCubeCutoff, 1 / (cutoff * cutoff * cutoff));
}

/**
 * @brief tests the CoulombPotentialConfig constructor
 */
TEST(TestPotentialSettings, coulombPotentialConfig)
{
    const Distance               cutoff = 10.0 * angstrom;
    const CoulombPotentialConfig config(cutoff);

    EXPECT_EQ(config.cutoff, cutoff);
    EXPECT_EQ(config.cutoffSquared, cutoff * cutoff);
    EXPECT_EQ(config.energyCutoff, 1 / cutoff);
    EXPECT_EQ(config.forceCutoff, 1 / (cutoff * cutoff));
    EXPECT_EQ(config.invCubeCutoff, 1 / (cutoff * cutoff * cutoff));
}

/**
 * @brief tests Coulomb long range type setter
 */
TEST(TestPotentialSettings, coulombLRType)
{
    PotentialSettings settings;

    settings.set_coulombLRTypeByUser(CoulombLongRangeType::WOLF);
    EXPECT_EQ(settings.get_coulombLRType(), CoulombLongRangeType::WOLF);

    settings.set_coulombLRTypeByUser(CoulombLongRangeType::REACTION_FIELD);
    EXPECT_EQ(
        settings.get_coulombLRType(),
        CoulombLongRangeType::REACTION_FIELD
    );
}

/**
 * @brief tests non Coulomb type setter
 */
TEST(TestPotentialSettings, nonCoulombType)
{
    PotentialSettings settings;

    settings.set_nonCoulombTypeByUser(NonCoulombType::LJ);
    EXPECT_EQ(settings.get_nonCoulombType(), NonCoulombType::LJ);

    settings.set_nonCoulombTypeByUser(NonCoulombType::BUCKINGHAM);
    EXPECT_EQ(settings.get_nonCoulombType(), NonCoulombType::BUCKINGHAM);
}

/**
 * @brief tests 1-4 scaling setters
 */
TEST(TestPotentialSettings, scale14)
{
    PotentialSettings settings;

    settings.set_scale14CoulombByUser(0.5);
    settings.set_scale14VDWByUser(0.25);

    EXPECT_DOUBLE_EQ(settings.get_scale14Coulomb(), 0.5);
    EXPECT_DOUBLE_EQ(settings.get_scale14VDW(), 0.25);
}

/**
 * @brief tests Wolf parameter setter
 */
TEST(TestPotentialSettings, wolfParameter)
{
    PotentialSettings settings;
    const InvDistance wolf = 0.5 / angstrom;

    settings.set_wolfParameterByUser(wolf);
    EXPECT_EQ(settings.get_wolfParameter(), wolf);
}

/**
 * @brief tests reaction-field settings
 */
TEST(TestPotentialSettings, reactionFieldSettings)
{
    PotentialSettings potentialSettings;
    potentialSettings.set_reactionFieldEpsilonByUser(80.0);
    EXPECT_DOUBLE_EQ(potentialSettings.get_reactionFieldEpsilon(), 80.0);
}

/**
 * @brief tests setting the Coulomb radius cutoff updates the whole config
 */
TEST(TestPotentialSettings, setCoulombRadiusCutoffByUser)
{
    PotentialSettings settings;
    const Distance    cutoff = 8.0 * angstrom;

    settings.setCoulombRadiusCutoffByUser(cutoff);

    EXPECT_EQ(settings.get_coulombRadiusCutoff(), cutoff);
    EXPECT_EQ(settings.get_coulombConfig().cutoff, cutoff);
    EXPECT_EQ(settings.get_coulombConfig().cutoffSquared, cutoff * cutoff);
    EXPECT_EQ(settings.get_coulombConfig().energyCutoff, 1 / cutoff);
    EXPECT_EQ(settings.get_coulombConfig().forceCutoff, 1 / (cutoff * cutoff));
    EXPECT_EQ(
        settings.get_coulombConfig().invCubeCutoff,
        1 / (cutoff * cutoff * cutoff)
    );
}

/**
 * @brief non Coulomb radius cutoffs are unset before finalize
 */
TEST(TestPotentialSettings, nonCoulombRadiusCutoffsThrowBeforeFinalize)
{
    const PotentialSettings settings;

    EXPECT_THROW_MSG(
        static_cast<void>(settings.get_nonCoulombRadiusCutoff()),
        exc::SettingsException,
        "Non coulomb radius cut off: Setting value is not set and no default "
        "is available."
    );
    EXPECT_THROW_MSG(
        static_cast<void>(settings.get_nonCoulombRadiusCutoffWater()),
        exc::SettingsException,
        "Non coulomb radius cut off for water models: Setting value is not "
        "set and no default is available."
    );
}

/**
 * @brief finalize falls back to the Coulomb cutoff for both non Coulomb radii
 */
TEST(TestPotentialSettings, finalizeDefaultsToCoulombCutoff)
{
    PotentialSettings settings;
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(
        settings.get_nonCoulombRadiusCutoff(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
    EXPECT_EQ(
        settings.get_nonCoulombRadiusCutoffWater(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
    EXPECT_EQ(
        settings.get_coulombRadiusCutoff(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
}

/**
 * @brief finalize uses the user defined Coulomb cutoff as fallback
 */
TEST(TestPotentialSettings, finalizeUsesUserCoulombCutoff)
{
    PotentialSettings settings;
    const Distance    cutoff = 9.0 * angstrom;

    settings.setCoulombRadiusCutoffByUser(cutoff);
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(settings.get_nonCoulombRadiusCutoff(), cutoff);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), cutoff);
}

/**
 * @brief a user defined non Coulomb radius is kept and inherited by water
 */
TEST(TestPotentialSettings, finalizeKeepsUserNonCoulombRadius)
{
    PotentialSettings settings;
    const Distance    nonCoulomb = 7.0 * angstrom;

    settings.set_nonCoulombRadiusCutoffByUser(nonCoulomb);
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(settings.get_nonCoulombRadiusCutoff(), nonCoulomb);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), nonCoulomb);
    EXPECT_EQ(
        settings.get_coulombRadiusCutoff(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
}

/**
 * @brief a user defined water radius does not affect the general radius
 */
TEST(TestPotentialSettings, finalizeKeepsUserWaterRadius)
{
    PotentialSettings settings;
    const Distance    water = 6.0 * angstrom;

    settings.set_nonCoulombRadiusCutoffWaterByUser(water);
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), water);
    EXPECT_EQ(
        settings.get_nonCoulombRadiusCutoff(),
        defaults::COULOMB_CUT_OFF_DEFAULT
    );
}

/**
 * @brief both non Coulomb radii set by the user are kept independently
 */
TEST(TestPotentialSettings, finalizeKeepsBothUserRadii)
{
    PotentialSettings settings;
    const Distance    nonCoulomb = 7.0 * angstrom;
    const Distance    water      = 6.0 * angstrom;

    settings.set_nonCoulombRadiusCutoffByUser(nonCoulomb);
    settings.set_nonCoulombRadiusCutoffWaterByUser(water);
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(settings.get_nonCoulombRadiusCutoff(), nonCoulomb);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), water);
}

/**
 * @brief QM only jobs zero the Coulomb config and the derived radii
 */
TEST(TestPotentialSettings, finalizeQMOnlyZeroesCoulombCutoff)
{
    PotentialSettings settings;
    settings.finalize(JobType::QM_MD);

    const Distance zero = Distance::zero();

    EXPECT_EQ(settings.get_coulombRadiusCutoff(), zero);
    EXPECT_EQ(settings.get_coulombConfig().cutoff, zero);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoff(), zero);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), zero);
}

/**
 * @brief QM only jobs keep explicitly given non Coulomb radii
 */
TEST(TestPotentialSettings, finalizeQMOnlyKeepsUserRadii)
{
    PotentialSettings settings;
    const Distance    nonCoulomb = 7.0 * angstrom;
    const Distance    water      = 6.0 * angstrom;

    settings.set_nonCoulombRadiusCutoffByUser(nonCoulomb);
    settings.set_nonCoulombRadiusCutoffWaterByUser(water);
    settings.finalize(JobType::QM_MD);

    EXPECT_EQ(settings.get_coulombRadiusCutoff(), Distance::zero());
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoff(), nonCoulomb);
    EXPECT_EQ(settings.get_nonCoulombRadiusCutoffWater(), water);
}

/**
 * @brief non QM-only job types (hybrid, optimization) keep the Coulomb cutoff
 */
TEST(TestPotentialSettings, finalizeNonQMOnlyKeepsCoulombCutoff)
{
    for (const auto jobType :
         {JobType::QMMM_MD, JobType::MM_OPT, JobType::MM_HESSIAN})
    {
        PotentialSettings settings;
        settings.finalize(jobType);

        EXPECT_EQ(
            settings.get_coulombRadiusCutoff(),
            defaults::COULOMB_CUT_OFF_DEFAULT
        );
        EXPECT_EQ(
            settings.get_nonCoulombRadiusCutoff(),
            defaults::COULOMB_CUT_OFF_DEFAULT
        );
    }
}

/**
 * @brief finalize does not touch the other settings
 */
TEST(TestPotentialSettings, finalizeLeavesOtherSettingsUntouched)
{
    PotentialSettings settings;
    settings.set_coulombLRTypeByUser(CoulombLongRangeType::WOLF);
    settings.set_nonCoulombTypeByUser(NonCoulombType::LJ);
    settings.set_scale14CoulombByUser(0.5);
    settings.set_scale14VDWByUser(0.25);
    settings.set_reactionFieldEpsilonByUser(80.0);
    settings.finalize(JobType::MM_MD);

    EXPECT_EQ(settings.get_coulombLRType(), CoulombLongRangeType::WOLF);
    EXPECT_EQ(settings.get_nonCoulombType(), NonCoulombType::LJ);
    EXPECT_DOUBLE_EQ(settings.get_scale14Coulomb(), 0.5);
    EXPECT_DOUBLE_EQ(settings.get_scale14VDW(), 0.25);
    EXPECT_DOUBLE_EQ(settings.get_reactionFieldEpsilon(), 80.0);
}
