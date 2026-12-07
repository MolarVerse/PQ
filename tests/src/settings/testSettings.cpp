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

#include "enums/integrator.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "referenceSettings.hpp"
#include "throwWithMessage.hpp"

TEST(TestSettings, stringJobTypeTest)
{
    EXPECT_EQ(JobTypeMeta::toString(JobType::MM_MD), "MM_MD");
    EXPECT_EQ(JobTypeMeta::toString(JobType::QM_MD), "QM_MD");
    EXPECT_EQ(JobTypeMeta::toString(JobType::QMMM_MD), "QMMM_MD");
    EXPECT_EQ(
        JobTypeMeta::toString(JobType::RING_POLYMER_QM_MD),
        "RING_POLYMER_QM_MD"
    );
    EXPECT_EQ(JobTypeMeta::toString(JobType::MM_OPT), "MM_OPT");
}

TEST(TestSettings, setJobTypeTest)
{
    using enum JobType;

    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(generalSettings.get_jobType(), MM_MD);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(generalSettings.get_jobType(), QM_MD);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(generalSettings.get_jobType(), RING_POLYMER_QM_MD);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(generalSettings.get_jobType(), QMMM_MD);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(generalSettings.get_jobType(), MM_OPT);
}

TEST(TestSettings, setFloatingPointTypeTest)
{
    using enum FPType;

    GeneralSettings generalSettings;
    generalSettings.set_floatingPointTypeByUser(FLOAT);
    EXPECT_EQ(generalSettings.get_floatingPointType(), FLOAT);

    generalSettings.set_floatingPointTypeByUser(DOUBLE);
    EXPECT_EQ(generalSettings.get_floatingPointType(), DOUBLE);

    generalSettings.set_floatingPointTypeByUser(FLOAT);
    EXPECT_EQ(generalSettings.getFloatingPointPybindString(), "float32");

    generalSettings.set_floatingPointTypeByUser(DOUBLE);
    EXPECT_EQ(generalSettings.getFloatingPointPybindString(), "float64");
}

TEST(TestSettings, setRandomSeedTest)
{
    GeneralSettings generalSettings;
    generalSettings.set_randomSeedByUser(73);
    EXPECT_EQ(generalSettings.get_randomSeed(), 73);
}

TEST(TestSettings, setIsRandomSeedTest)
{
    GeneralSettings generalSettings;
    generalSettings.set_randomSeedByUser(73);
    EXPECT_EQ(generalSettings.is_randomSeedSetByUser(), true);

    // There is no direct method to unset the random seed, so we simulate by
    // creating a new instance
    GeneralSettings generalSettings2;
    EXPECT_EQ(generalSettings2.is_randomSeedSetByUser(), false);
}

TEST(TestSettings, isQMOnlyJobTypeTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isQMOnlyJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isQMOnlyJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isQMOnlyJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isQMOnlyJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isQMOnlyJobType(generalSettings.get_jobType()), false);
}

TEST(TestSettings, isMMOnlyJobTypeTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isMMOnlyJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isMMOnlyJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isMMOnlyJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isMMOnlyJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isMMOnlyJobType(generalSettings.get_jobType()), true);
}

TEST(TestSettings, isHybridJobTypeTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isHybridJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isHybridJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isHybridJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isHybridJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isHybridJobType(generalSettings.get_jobType()), false);
}

TEST(TestSettings, isMDJobTypeTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isMDJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isMDJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isMDJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isMDJobType(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isMDJobType(generalSettings.get_jobType()), false);
}

TEST(TestSettings, isOptJobTypeTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isOptJobType(generalSettings.get_jobType()), true);
}

TEST(TestSettings, isMMActivatedTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isMMActivated(generalSettings.get_jobType()), true);
}

TEST(TestSettings, isQMActivatedTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isQMActivated(generalSettings.get_jobType()), false);
}

TEST(TestSettings, isRingPolymerMDActivatedTest)
{
    using enum JobType;
    GeneralSettings generalSettings;
    generalSettings.set_jobTypeByUser(MM_MD);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(QM_MD);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(RING_POLYMER_QM_MD);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), true);

    generalSettings.set_jobTypeByUser(QMMM_MD);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), false);

    generalSettings.set_jobTypeByUser(MM_OPT);
    EXPECT_EQ(isRingPolymerMDActivated(generalSettings.get_jobType()), false);
}

TEST(TestGeneralSettingsFinalize, jobTypeMustBeSpecified)
{
    GeneralSettings   generalSettings;
    ReferenceSettings referenceSettings;

    ASSERT_THROW_MSG(
        generalSettings.finalize(referenceSettings),
        exc::InputFileException,
        "JobType must be specified in the input file."
    );
}

TEST(TestGeneralSettingsFinalize, mdJobTypeDefaultsToVelocityVerlet)
{
    for (const auto jobType :
         {JobType::MM_MD,
          JobType::QM_MD,
          JobType::QMMM_MD,
          JobType::RING_POLYMER_QM_MD})
    {
        GeneralSettings   generalSettings;
        ReferenceSettings referenceSettings;
        generalSettings.set_jobTypeByUser(jobType);

        EXPECT_NO_THROW(generalSettings.finalize(referenceSettings));
        EXPECT_EQ(
            generalSettings.get_integrator(),
            IntegratorType::VELOCITY_VERLET
        );
        EXPECT_TRUE(referenceSettings.get_referenceFileNames().contains(
            ReferenceFiles::VELOCITY_VERLET_FILE
        ));
    }
}

TEST(TestGeneralSettingsFinalize, mdJobTypeWithExplicitVelocityVerlet)
{
    GeneralSettings   generalSettings;
    ReferenceSettings referenceSettings;
    generalSettings.set_jobTypeByUser(JobType::MM_MD);
    generalSettings.set_integratorByUser(IntegratorType::VELOCITY_VERLET);

    EXPECT_NO_THROW(generalSettings.finalize(referenceSettings));
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().contains(
        ReferenceFiles::VELOCITY_VERLET_FILE
    ));
}

TEST(TestGeneralSettingsFinalize, mdJobTypeRejectsNoneIntegrator)
{
    GeneralSettings   generalSettings;
    ReferenceSettings referenceSettings;
    generalSettings.set_jobTypeByUser(JobType::MM_MD);
    generalSettings.set_integratorByUser(IntegratorType::NONE);

    ASSERT_THROW_MSG(
        generalSettings.finalize(referenceSettings),
        exc::InputFileException,
        "Integrator type 'NONE' is not allowed for MD job types."
    );
}

TEST(TestGeneralSettingsFinalize, nonMDJobTypeSetsIntegratorToNone)
{
    GeneralSettings   generalSettings;
    ReferenceSettings referenceSettings;
    generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    EXPECT_NO_THROW(generalSettings.finalize(referenceSettings));
    EXPECT_EQ(generalSettings.get_integrator(), IntegratorType::NONE);
    EXPECT_TRUE(referenceSettings.get_referenceFileNames().empty());
}

TEST(TestGeneralSettingsFinalize, nonMDJobTypeRejectsUserIntegrator)
{
    GeneralSettings   generalSettings;
    ReferenceSettings referenceSettings;
    generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    generalSettings.set_integratorByUser(IntegratorType::VELOCITY_VERLET);

    ASSERT_THROW_MSG(
        generalSettings.finalize(referenceSettings),
        exc::InputFileException,
        "Integrator type should not be specified for non-MD job types."
    );
}
