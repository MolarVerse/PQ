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

#include "enums/jobType.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "referenceSettings.hpp"
#include "throwWithMessage.hpp"

namespace
{
    constexpr auto *CV_ERROR_MESSAGE =
        "Enhanced sampling can only be used with MD job types and not with "
        "ring polymer MD.";

    /**
     * @brief finalizes general settings of the given job type
     */
    void finalize(JobType jobType, bool cvsActivated)
    {
        GeneralSettings   generalSettings;
        ReferenceSettings referenceSettings;

        generalSettings.set_jobTypeByUser(jobType);

        if (cvsActivated)
        {
            generalSettings.set_cvsActivatedByUser(true);
        }

        generalSettings.finalize(referenceSettings);
    }
}   // namespace

/**
 * @brief enhanced sampling is deactivated by default
 */
TEST(TestGeneralSettings, cvsAreDeactivatedByDefault)
{
    const GeneralSettings generalSettings;

    EXPECT_FALSE(generalSettings.get_cvsActivated());
}

/**
 * @brief enhanced sampling is available for all MD job types except ring
 * polymer MD
 */
TEST(TestGeneralSettings, cvsAreAllowedForMDJobTypes)
{
    EXPECT_NO_THROW(finalize(JobType::MM_MD, true));
    EXPECT_NO_THROW(finalize(JobType::QM_MD, true));
    EXPECT_NO_THROW(finalize(JobType::QMMM_MD, true));
}

/**
 * @brief enhanced sampling is rejected for all non-MD job types
 */
TEST(TestGeneralSettings, cvsAreRejectedForNonMDJobTypes)
{
    EXPECT_THROW_MSG(
        finalize(JobType::MM, true),
        exc::InputFileException,
        CV_ERROR_MESSAGE
    );
    EXPECT_THROW_MSG(
        finalize(JobType::QM, true),
        exc::InputFileException,
        CV_ERROR_MESSAGE
    );
    EXPECT_THROW_MSG(
        finalize(JobType::OPT, true),
        exc::InputFileException,
        CV_ERROR_MESSAGE
    );
}

/**
 * @brief enhanced sampling is rejected for ring polymer MD
 */
TEST(TestGeneralSettings, cvsAreRejectedForRingPolymerMD)
{
    EXPECT_THROW_MSG(
        finalize(JobType::RING_POLYMER_QM_MD, true),
        exc::InputFileException,
        CV_ERROR_MESSAGE
    );
}

/**
 * @brief the job types above are fine as long as no CVs are requested
 */
TEST(TestGeneralSettings, jobTypesWithoutCVsAreUnaffected)
{
    EXPECT_NO_THROW(finalize(JobType::MM, false));
    EXPECT_NO_THROW(finalize(JobType::OPT, false));
    EXPECT_NO_THROW(finalize(JobType::MM_MD, false));
    EXPECT_NO_THROW(finalize(JobType::RING_POLYMER_QM_MD, false));
}
