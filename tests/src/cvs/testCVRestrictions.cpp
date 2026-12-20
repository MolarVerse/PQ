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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <variant>
#include <vector>

#include "cvs/cv/cvRestrictions.hpp"
#include "cvs/cv/cvSettings.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"

namespace
{
    std::vector<GlobalAtomIndex> atomIndices(const std::vector<size_t> &values)
    {
        std::vector<GlobalAtomIndex> result;
        result.reserve(values.size());
        for (const auto value : values)
        {
            result.emplace_back(value);
        }

        return result;
    }
}   // namespace

/**
 * @brief the CVs of a fixed size need exactly their atoms, the gyration radius
 * at least two, and only the gyration radius can be mass weighted
 */
TEST(TestCVRestrictions, restrictionsOfTheTypes)
{
    const auto distance = cv::getCVRestrictions(CVType::Distance);
    EXPECT_EQ(distance.nAtoms, 2);
    EXPECT_EQ(distance.nAtomsCondition, Equality::EQ);
    EXPECT_FALSE(distance.duplicatedAtomsAllowed);
    EXPECT_FALSE(distance.massWeightedAllowed);

    const auto angle = cv::getCVRestrictions(CVType::Angle);
    EXPECT_EQ(angle.nAtoms, 3);
    EXPECT_EQ(angle.nAtomsCondition, Equality::EQ);
    EXPECT_FALSE(angle.massWeightedAllowed);

    const auto dihedral = cv::getCVRestrictions(CVType::Dihedral);
    EXPECT_EQ(dihedral.nAtoms, 4);
    EXPECT_EQ(dihedral.nAtomsCondition, Equality::EQ);
    EXPECT_FALSE(dihedral.massWeightedAllowed);

    const auto gyration = cv::getCVRestrictions(CVType::GyrationRadius);
    EXPECT_EQ(gyration.nAtoms, 2);
    EXPECT_EQ(gyration.nAtomsCondition, Equality::MIN);
    EXPECT_FALSE(gyration.duplicatedAtomsAllowed);
    EXPECT_TRUE(gyration.massWeightedAllowed);
}

TEST(TestCVRestrictions, exactNumberOfAtoms)
{
    const auto restrictions = cv::getCVRestrictions(CVType::Angle);

    EXPECT_NO_THROW(
        cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
            restrictions,
            3,
            CVLabel("bend"),
            std::nullopt
        )
    );
    EXPECT_THROW_MSG(
        cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
            restrictions,
            2,
            CVLabel("bend"),
            std::nullopt
        ),
        exc::CVFileException,
        "CV 'bend': expected 3 atoms, got 2"
    );
}

/**
 * @brief a message is put in front of the description of the error
 */
TEST(TestCVRestrictions, messageIsPrepended)
{
    const auto restrictions = cv::getCVRestrictions(CVType::GyrationRadius);

    EXPECT_THROW_MSG(
        cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
            restrictions,
            1,
            CVLabel("rg"),
            std::string("CVInputFile line 7")
        ),
        exc::CVFileException,
        "CVInputFile line 7: CV 'rg': expected at least 2 atoms, got 1"
    );
}

TEST(TestCVRestrictions, minimumNumberOfAtoms)
{
    const auto restrictions = cv::getCVRestrictions(CVType::GyrationRadius);

    for (const size_t nAtoms : {2UL, 3UL, 120UL})
    {
        EXPECT_NO_THROW(
            cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
                restrictions,
                nAtoms,
                CVLabel("rg"),
                std::nullopt
            )
        );
    }

    EXPECT_THROW_MSG(
        cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
            restrictions,
            0,
            CVLabel("rg"),
            std::nullopt
        ),
        exc::CVFileException,
        "CV 'rg': expected at least 2 atoms, got 0"
    );
}

TEST(TestCVRestrictions, duplicatedAtoms)
{
    const auto restrictions = cv::getCVRestrictions(CVType::GyrationRadius);

    EXPECT_NO_THROW(
        cv::checkDuplicatedAtoms<ExceptionType::CVFileError>(
            atomIndices({0, 1, 2, 3}),
            restrictions,
            CVLabel("rg"),
            std::nullopt
        )
    );
    EXPECT_THROW_MSG(
        cv::checkDuplicatedAtoms<ExceptionType::CVFileError>(
            atomIndices({0, 4, 2, 4}),
            restrictions,
            CVLabel("rg"),
            std::string("CVInputFile line 3")
        ),
        exc::CVFileException,
        "CVInputFile line 3: CV 'rg': atom 5 appears more than once"
    );
}

/**
 * @brief only the gyration radius has settings
 */
TEST(TestCVSettings, settingsOfTheTypes)
{
    EXPECT_TRUE(
        std::holds_alternative<std::monostate>(
            cv::makeCVSettings(CVType::Distance)
        )
    );
    EXPECT_TRUE(
        std::holds_alternative<std::monostate>(cv::makeCVSettings(CVType::Angle)
        )
    );
    EXPECT_TRUE(
        std::holds_alternative<std::monostate>(
            cv::makeCVSettings(CVType::Dihedral)
        )
    );
    EXPECT_TRUE(
        std::holds_alternative<cv::GyrationRadiusSettings>(
            cv::makeCVSettings(CVType::GyrationRadius)
        )
    );
}

TEST(TestCVSettings, setMassWeighting)
{
    auto settings = cv::makeCVSettings(CVType::GyrationRadius);

    cv::setMassWeighting(settings, true);
    EXPECT_TRUE(std::get<cv::GyrationRadiusSettings>(settings).massWeighted);

    cv::setMassWeighting(settings, false);
    EXPECT_FALSE(std::get<cv::GyrationRadiusSettings>(settings).massWeighted);
}

/**
 * @brief an internal exception appends a hint to report the bug to its
 * message, so only the beginning of the message is compared
 */
TEST(TestCVSettings, massWeightingOfACVWithoutSettings)
{
    auto settings = cv::makeCVSettings(CVType::Distance);

    try
    {
        cv::setMassWeighting(settings, true);
        FAIL() << "Expected an InternalException, nothing was thrown";
    }
    catch (const exc::InternalException &exception)
    {
        EXPECT_THAT(
            std::string{exception.what()},
            ::testing::StartsWith(
                "Mass weighting cannot be applied to CV type that does not "
                "support settings"
            )
        );
    }
}
