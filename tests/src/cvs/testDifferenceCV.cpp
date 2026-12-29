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

#include <functional>
#include <numbers>
#include <string>
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvForceCheck.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/differenceCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    /**
     * @brief a difference CV that also drops the caches of the CVs it is made
     * of, as the bias manager does for all CVs before every step
     */
    template <typename Q>
    class FreshDifferenceCV : public cv::DifferenceCV<Q>
    {
       public:
        using cv::DifferenceCV<Q>::DifferenceCV;

        void clearCache() override;
    };

    template <typename Q>
    void FreshDifferenceCV<Q>::clearCache()
    {
        for (auto &underlying : this->_get_cvs())
        {
            underlying->clearCache();
        }
        cv::DifferenceCV<Q>::clearCache();
    }
}   // namespace

namespace
{
    /**
     * @brief an internal exception appends a hint to report the bug to its
     * message, so only the beginning of the message is compared
     */
    void expectInternalException(
        const std::function<void()> &callable,
        const std::string           &message
    )
    {
        try
        {
            callable();
            FAIL() << "Expected an InternalException, nothing was thrown";
        }
        catch (const exc::InternalException &exception)
        {
            EXPECT_THAT(
                std::string{exception.what()},
                ::testing::StartsWith(message)
            );
        }
    }
}   // namespace

/**
 * @class TestDifferenceCV
 *
 * @brief the difference of two distances (or angles) as a CV of CVs
 */
class TestDifferenceCV : public TestCV
{
   protected:
    std::vector<molsys::Atom *> _atoms;

    void _build(const std::vector<std::array<double, 3>> &positions);
};

void TestDifferenceCV::_build(
    const std::vector<std::array<double, 3>> &positions
)
{
    double massInGPerMol = 1.0;
    for (const auto &position : positions)
    {
        auto *atom = _addAtom(position);
        atom->set_mass(massInGPerMol * g_per_mol);
        massInGPerMol += 2.5;
        _atoms.push_back(atom);
    }
}

/**
 * @brief the value is the first CV minus the second CV
 */
TEST_F(TestDifferenceCV, calculateIsFirstMinusSecond)
{
    _build({{0.0, 0.0, 0.0}, {3.0, 4.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 3.0}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    cv::DifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    EXPECT_DOUBLE_EQ(
        difference.calculate(_simulationBox).numerical_value_in(angstrom),
        3.0
    );

    cv::DifferenceCV<Pos> reversed(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(second),
         mstd::Ref<cv::CollectiveVariable<Pos>>(first)},
        CVLabel("reversed"),
        std::monostate{}
    );

    EXPECT_DOUBLE_EQ(
        reversed.calculate(_simulationBox).numerical_value_in(angstrom),
        -3.0
    );
}

/**
 * @brief the value is cached until the cache is cleared
 */
TEST_F(TestDifferenceCV, calculateUsesTheCache)
{
    _build({{0.0, 0.0, 0.0}, {3.0, 4.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 3.0}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    FreshDifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    EXPECT_DOUBLE_EQ(
        difference.calculate(_simulationBox).numerical_value_in(angstrom),
        3.0
    );

    _setPosition(_atoms[3], {0.0, 0.0, 5.0});
    EXPECT_DOUBLE_EQ(
        difference.calculate(_simulationBox).numerical_value_in(angstrom),
        3.0
    );

    difference.clearCache();
    EXPECT_DOUBLE_EQ(
        difference.calculate(_simulationBox).numerical_value_in(angstrom),
        1.0
    );
}

/**
 * @brief difference of two values is delegated to the first CV
 */
TEST_F(TestDifferenceCV, differenceOfValues)
{
    _build({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 3.0}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    cv::DifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    EXPECT_DOUBLE_EQ(
        difference.difference(5.0 * angstrom, 2.0 * angstrom)
            .numerical_value_in(angstrom),
        3.0
    );
}

/**
 * @brief the difference of two angles, with the difference of the angle CV
 */
TEST_F(TestDifferenceCV, differenceOfAngles)
{
    // the vertex of an angle is its first atom
    _build(
        {{0.0, 0.0, 0.0},
         {1.0, 0.0, 0.0},
         {0.0, 1.0, 0.0},
         {0.0, 0.0, 0.0},
         {2.0, 0.0, 0.0},
         {1.0, 1.0, 0.0}}
    );

    cv::AngleCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1], _atoms[2]}
    );
    cv::AngleCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[3], _atoms[4], _atoms[5]}
    );

    cv::DifferenceCV<Angle> difference(
        {mstd::Ref<cv::CollectiveVariable<Angle>>(first),
         mstd::Ref<cv::CollectiveVariable<Angle>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    // 90 degrees - 45 degrees
    EXPECT_NEAR(
        difference.calculate(_simulationBox).numerical_value_in(rad),
        std::numbers::pi / 4.0,
        1e-12
    );
    EXPECT_NEAR(
        difference.difference(0.1 * rad, 0.3 * rad).numerical_value_in(rad),
        first.difference(0.1 * rad, 0.3 * rad).numerical_value_in(rad),
        1e-14
    );

    // the bias force and the description work for angles as well
    const auto slope        = cvtest::unitSlope<Angle>();
    const auto virialFirst  = first.applyBiasForce(_simulationBox, slope);
    const auto virialSecond = second.applyBiasForce(_simulationBox, -slope);
    const auto virialBoth   = difference.applyBiasForce(_simulationBox, slope);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            EXPECT_NEAR(
                virialBoth[row][column].numerical_value_in(kcal_per_mol),
                (virialFirst[row][column] + virialSecond[row][column])
                    .numerical_value_in(kcal_per_mol),
                1e-10
            );
        }
    }

    const auto text = difference.describe();
    EXPECT_NE(text.find("DifferenceCV"), std::string::npos);
    EXPECT_NE(text.find(CVLabel("first").toString()), std::string::npos);
}

/**
 * @brief the bias force acts with +dE/dCV on the first and -dE/dCV on the
 * second CV, so that it is the gradient of the difference
 */
TEST_F(TestDifferenceCV, forcesMatchFiniteDifferences)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.9}, {4.0, 4.4, 3.1}, {5.2, 6.0, 4.8}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    FreshDifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        difference,
        _simulationBox,
        _atoms
    );
}

/**
 * @brief the forces also work when both CVs share an atom
 */
TEST_F(TestDifferenceCV, forcesWithASharedAtomMatchFiniteDifferences)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.9}, {5.2, 6.0, 4.8}});

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[0], _atoms[2]}
    );

    FreshDifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    cvtest::expectForcesMatchFiniteDifferences(
        difference,
        _simulationBox,
        _atoms
    );
}

/**
 * @brief a difference is made of exactly two CVs
 */
TEST_F(TestDifferenceCV, constructionNeedsTwoCVs)
{
    _build({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}});

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );

    const mstd::Ref<cv::CollectiveVariable<Pos>> ref(first);

    expectInternalException(
        [&]()
        {
            static_cast<void>(
                cv::DifferenceCV<Pos>({ref}, CVLabel("delta"), std::monostate{})
            );
        },
        "DifferenceCV 'delta' needs exactly 2 CVs, got 1"
    );
    expectInternalException(
        [&]()
        {
            static_cast<void>(
                cv::DifferenceCV<Pos>({}, CVLabel("delta"), std::monostate{})
            );
        },
        "DifferenceCV 'delta' needs exactly 2 CVs, got 0"
    );
    EXPECT_NO_THROW(
        cv::DifferenceCV<Pos>({ref, ref}, CVLabel("delta"), std::monostate{})
    );
}

/**
 * @brief the virial is the sum of the virials of the two CVs
 */
TEST_F(TestDifferenceCV, virialIsTheSumOfBothCVs)
{
    _build({{2.1, 3.3, 4.2}, {3.4, 2.2, 5.9}, {4.0, 4.4, 3.1}, {5.2, 6.0, 4.8}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    cv::DifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    const auto slope = cvtest::unitSlope<Pos>();

    const auto virialFirst  = first.applyBiasForce(_simulationBox, slope);
    const auto virialSecond = second.applyBiasForce(_simulationBox, -slope);
    const auto virialBoth   = difference.applyBiasForce(_simulationBox, slope);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            EXPECT_NEAR(
                virialBoth[row][column].numerical_value_in(kcal_per_mol),
                (virialFirst[row][column] + virialSecond[row][column])
                    .numerical_value_in(kcal_per_mol),
                1e-10
            );
        }
    }
}

/**
 * @brief the description names the CV and the two CVs it is made of
 */
TEST_F(TestDifferenceCV, describe)
{
    _build({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 3.0}}
    );

    cv::DistanceCV first(
        CVLabel("first"),
        std::monostate{},
        {_atoms[0], _atoms[1]}
    );
    cv::DistanceCV second(
        CVLabel("second"),
        std::monostate{},
        {_atoms[2], _atoms[3]}
    );

    cv::DifferenceCV<Pos> difference(
        {mstd::Ref<cv::CollectiveVariable<Pos>>(first),
         mstd::Ref<cv::CollectiveVariable<Pos>>(second)},
        CVLabel("difference"),
        std::monostate{}
    );

    const auto text = difference.describe();
    EXPECT_NE(text.find("DifferenceCV"), std::string::npos);
    EXPECT_NE(text.find(CVLabel("difference").toString()), std::string::npos);
    EXPECT_NE(text.find(CVLabel("first").toString()), std::string::npos);
    EXPECT_NE(text.find(CVLabel("second").toString()), std::string::npos);
}
