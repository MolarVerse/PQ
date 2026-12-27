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
#include <variant>
#include <vector>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "cvs/cvInfo/cvSpec.hpp"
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
        {.label = CVLabel{"d2"},
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{1}, GlobalAtomIndex{2}}}},
        {.label = CVLabel{"d1"},
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{1}}}},
        {.label        = CVLabel{"a1"},
         .type         = CVType::Angle,
         .dependencies = cv::AtomicCVDependency{
             {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
         }},
    };
    const std::vector<cv::BiasSpec> biasSpecs = {
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        },
    };

    auto cvRegistry = cv::BiasFactory::makeCVs(cvSpecs, _simulationBox);
    auto manager =
        std::make_unique<cv::BiasManager>(std::move(cvRegistry), cvSpecs);
    for (const auto &biasSpec : biasSpecs)
    {
        manager->addBiasEntry(
            cv::BiasFactory::makeBias(biasSpec, manager->get_cvRegistry())
        );
    }
    return manager;
}

/**
 * @brief the CV entries and the bias entries follow the order of the specs
 */
TEST_F(TestBiasManager, entriesAreOrdered)
{
    auto manager = _makeManager();

    ASSERT_EQ(manager->get_cvEntries().size(), 3);
    EXPECT_EQ(manager->get_cvEntries()[0].label, CVLabel{"d2"});
    EXPECT_EQ(manager->get_cvEntries()[1].label, CVLabel{"d1"});
    EXPECT_EQ(manager->get_cvEntries()[2].label, CVLabel{"a1"});

    // the type of the value is known before the first calculation
    EXPECT_TRUE(
        std::holds_alternative<Distance>(manager->get_cvEntries()[0].value)
    );
    EXPECT_TRUE(
        std::holds_alternative<Angle>(manager->get_cvEntries()[2].value)
    );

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

    // the values of all CVs are stored, also of those without a bias, and
    // not the deviation from the target
    const auto &cvEntries = manager->get_cvEntries();
    EXPECT_NEAR(
        std::get<Distance>(cvEntries[0].value).numerical_value_in(angstrom),
        4.0,
        1.0e-12
    );
    EXPECT_NEAR(
        std::get<Distance>(cvEntries[1].value).numerical_value_in(angstrom),
        3.0,
        1.0e-12
    );
    EXPECT_NEAR(
        std::get<Angle>(cvEntries[2].value).numerical_value_in(rad),
        M_PI / 2.0,
        1.0e-12
    );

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
        {.label = CVLabel{"wrapped"},
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{3}, GlobalAtomIndex{4}}}},
    };
    auto manager = std::make_unique<cv::BiasManager>(
        cv::BiasFactory::makeCVs(cvSpecs, _simulationBox),
        cvSpecs
    );
    manager->addBiasEntry(
        cv::BiasFactory::makeBias(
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

/**
 * @brief two biases on the same CV have their own energies, the total energy
 * and the forces are the sums of both
 */
TEST_F(TestBiasManager, twoBiasesOnTheSameCV)
{
    auto manager = _makeManager();
    manager->addBiasEntry(
        cv::BiasFactory::makeBias(
            cv::HarmonicSpec<Distance>{
                .cv     = CVLabel{"d1"},
                .target = 4.0 * angstrom,
                .k      = 4.0 * kcal_per_mol / (angstrom * angstrom)
            },
            manager->get_cvRegistry()
        )
    );

    manager->apply(_simulationBox, _physicalData);

    // d1 = 3 A: 0.5 * 10 * 1^2 = 5 and 0.5 * 4 * 1^2 = 2 kcal/mol
    ASSERT_EQ(manager->get_cvEntries().size(), 3);
    ASSERT_EQ(manager->get_biasEntries().size(), 2);
    EXPECT_NEAR(
        manager->get_biasEntries()[0].energy.numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
    EXPECT_NEAR(
        manager->get_biasEntries()[1].energy.numerical_value_in(kcal_per_mol),
        2.0,
        1.0e-12
    );
    EXPECT_NEAR(
        _physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol),
        7.0,
        1.0e-12
    );

    // the first bias pulls with 10, the second one pushes with 4 kcal/mol/A
    EXPECT_NEAR(_force(_simulationBox.get_atoms()[0].get(), 0), 6.0, 1.0e-12);
    EXPECT_NEAR(_force(_simulationBox.get_atoms()[1].get(), 0), -6.0, 1.0e-12);
}
