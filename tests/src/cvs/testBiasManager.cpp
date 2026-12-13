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

#include <cmath>
#include <vector>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

class TestBiasManager : public TestCV
{
   protected:
    void SetUp() override;

    [[nodiscard]]
    cv::BiasManager _makeManager() const;
};

void TestBiasManager::SetUp()
{
    TestCV::SetUp();
    _addAtom({0.0, 0.0, 0.0});
    _addAtom({3.0, 0.0, 0.0});
    _addAtom({3.0, 4.0, 0.0});
}

cv::BiasManager TestBiasManager::_makeManager() const
{
    const std::vector<cv::CVSpec> cvSpecs = {
        {.label       = CVLabel{"d2"},
         .type        = CVType::Distance,
         .atomIndices = {AtomIndex{1}, AtomIndex{2}}},
        {.label       = CVLabel{"d1"},
         .type        = CVType::Distance,
         .atomIndices = {AtomIndex{0}, AtomIndex{1}}},
        {.label       = CVLabel{"a1"},
         .type        = CVType::Angle,
         .atomIndices = {AtomIndex{1}, AtomIndex{0}, AtomIndex{2}}},
    };
    const std::vector<cv::BiasSpec> biasSpecs = {
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        },
    };

    return {cv::makeCVs(cvSpecs, _simulationBox), biasSpecs};
}

/**
 * @brief the CV entries are sorted by label and the bias entries follow the
 * order of the specs
 */
TEST_F(TestBiasManager, entriesAreOrdered)
{
    const auto manager = _makeManager();

    ASSERT_EQ(manager.get_cvEntries().size(), 3);
    EXPECT_EQ(manager.get_cvEntries()[0].label, CVLabel{"a1"});
    EXPECT_EQ(manager.get_cvEntries()[1].label, CVLabel{"d1"});
    EXPECT_EQ(manager.get_cvEntries()[2].label, CVLabel{"d2"});

    ASSERT_EQ(manager.get_biasEntries().size(), 1);
    EXPECT_EQ(manager.get_biasEntries()[0].bias->getCVLabel(), CVLabel{"d1"});
}

/**
 * @brief apply() refreshes the CV values and stores the bias energy of the
 * current step instead of accumulating it
 */
TEST_F(TestBiasManager, applyUpdatesValuesAndEnergies)
{
    auto manager = _makeManager();

    // d1 = 3 A, target 2 A, k = 10 -> 0.5 * 10 * 1^2 = 5 kcal/mol
    const auto total = manager.apply(_simulationBox);

    EXPECT_NEAR(total.numerical_value_in(kcal_per_mol), 5.0, 1.0e-12);
    EXPECT_NEAR(
        manager.get_biasEntries()[0].energy.numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );

    const auto &distance1 =
        std::get<Distance>(manager.getCVEntry(CVLabel{"d1"}).value);
    const auto &distance2 =
        std::get<Distance>(manager.getCVEntry(CVLabel{"d2"}).value);
    EXPECT_NEAR(distance1.numerical_value_in(angstrom), 3.0, 1.0e-12);
    EXPECT_NEAR(distance2.numerical_value_in(angstrom), 4.0, 1.0e-12);

    // a second call must not accumulate the energy
    const auto again = manager.apply(_simulationBox);
    EXPECT_NEAR(again.numerical_value_in(kcal_per_mol), 5.0, 1.0e-12);
    EXPECT_NEAR(
        manager.get_biasEntries()[0].energy.numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
}

/**
 * @brief an unknown label is reported
 */
TEST_F(TestBiasManager, getCVEntryThrowsOnUnknownLabel)
{
    const auto manager = _makeManager();

    EXPECT_THROW_MSG(
        static_cast<void>(manager.getCVEntry(CVLabel{"unknown"})),
        exc::CVException,
        "CV entry not found for label: CVLabel(unknown)"
    );
}
