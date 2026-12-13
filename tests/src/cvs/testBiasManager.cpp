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
#include <utility>
#include <vector>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "enums/cv.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

class TestBiasManager : public TestCV
{
   protected:
    void SetUp() override;

    std::unique_ptr<cv::BiasManager> _makeManager() const;
};

void TestBiasManager::SetUp()
{
    TestCV::SetUp();
    _addAtom({0.0, 0.0, 0.0});
    _addAtom({3.0, 0.0, 0.0});
    _addAtom({3.0, 4.0, 0.0});
}

std::unique_ptr<cv::BiasManager> TestBiasManager::_makeManager() const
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

    auto cvRegistry = cv::makeCVs(cvSpecs, _simulationBox);
    auto manager    = std::make_unique<cv::BiasManager>(std::move(cvRegistry));
    for (const auto &biasSpec : biasSpecs)
    {
        manager->addBiasEntry(
            cv::makeBias(biasSpec, manager->get_cvRegistry())
        );
    }
    return manager;
}

/**
 * @brief the CV entries are sorted by label and the bias entries follow the
 * order of the specs
 */
TEST_F(TestBiasManager, entriesAreOrdered)
{
    auto manager = _makeManager();

    ASSERT_EQ(manager->get_biasEntries().size(), 1);
    EXPECT_EQ(manager->get_biasEntries()[0].bias->getCVLabel(), CVLabel{"d1"});
}

/**
 * @brief apply() stores the CV value and the bias energy of the
 * current step instead of accumulating it
 */
TEST_F(TestBiasManager, applyUpdatesValuesAndEnergies)
{
    auto manager = _makeManager();

    // d1 = 3 A, target 2 A, k = 10 -> 0.5 * 10 * 1^2 = 5 kcal/mol
    manager->apply(_simulationBox, _physicalData);

    EXPECT_NEAR(
        _physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
    EXPECT_NEAR(
        manager->get_biasEntries()[0].energy.numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );

    // the entry stores the CV value (not the deviation from the target)
    const auto &cvValue =
        std::get<Distance>(manager->get_biasEntries()[0].cvValue);
    EXPECT_NEAR(cvValue.numerical_value_in(angstrom), 3.0, 1.0e-12);

    // a second call must not accumulate the energy
    manager->apply(_simulationBox, _physicalData);
    EXPECT_NEAR(
        _physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
    EXPECT_NEAR(
        manager->get_biasEntries()[0].energy.numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
}

/**
 * @brief the bias adds sum_i r_i (x) F_i of its forces to the virial
 */
TEST_F(TestBiasManager, applyAddsTheVirialOfTheBiasForces)
{
    auto manager = _makeManager();

    // d1 between (0, 0, 0) and (3, 0, 0), target 2 A, k = 10: the force on
    // the second atom is (-10, 0, 0), so that the virial is
    // (3, 0, 0) (x) (-10, 0, 0) -> xx = -30 kcal/mol
    manager->apply(_simulationBox, _physicalData);

    const auto &virial = _physicalData.get_virial();

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            const auto expected = (row == 0 && col == 0) ? -30.0 : 0.0;
            EXPECT_NEAR(
                virial[row][col].numerical_value_in(kcal_per_mol),
                expected,
                1.0e-10
            );
        }
    }
}

/**
 * @brief the virial of the bias forces does not depend on the periodic
 * wrapping of the atoms
 */
TEST_F(TestBiasManager, virialUsesTheMinimumImage)
{
    // two more atoms (indices 3 and 4) on both sides of the box boundary, 1 A
    // apart over the boundary
    auto *atom1 = _addAtom({0.5, 0.0, 0.0});
    auto *atom2 = _addAtom({9.5, 0.0, 0.0});

    const std::vector<cv::CVSpec> cvSpecs = {
        {.label       = CVLabel{"wrapped"},
         .type        = CVType::Distance,
         .atomIndices = {AtomIndex{3}, AtomIndex{4}}},
    };
    auto manager =
        std::make_unique<cv::BiasManager>(cv::makeCVs(cvSpecs, _simulationBox));
    manager->addBiasEntry(
        cv::makeBias(
            cv::HarmonicSpec<Distance>{
                .cv     = CVLabel{"wrapped"},
                .target = 2.0 * angstrom,
                .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
            },
            manager->get_cvRegistry()
        )
    );

    manager->apply(_simulationBox, _physicalData);

    // d = 1 A, target 2 A, k = 10 -> the atoms are pushed apart with 10
    // kcal/mol/A; the atom at 0.5 A is pushed to +x, the other one to -x
    EXPECT_NEAR(_force(atom1, 0), 10.0, 1.0e-10);
    EXPECT_NEAR(_force(atom2, 0), -10.0, 1.0e-10);

    // virial = (r2 - r1)_minimumImage (x) F2 = (-1, 0, 0) (x) (-10, 0, 0)
    EXPECT_NEAR(
        _physicalData.get_virial()[0][0].numerical_value_in(kcal_per_mol),
        10.0,
        1.0e-10
    );
}
