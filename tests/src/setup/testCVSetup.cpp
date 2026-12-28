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

#include <memory>

#include "atom.hpp"
#include "cvSetup.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "engine.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "testSetup.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    void addAtom(molsys::SimulationBox &simulationBox, double xPosition)
    {
        molsys::Atom atom;
        atom.set_position(linalg::Vec3D{xPosition, 0.0, 0.0} * angstrom);

        simulationBox.addMolecule(
            {.molecule = molsys::Molecule{MolType{0}}, .atoms = {atom}}
        );
    }

    cv::CVSpecManager makeCVSpecs()
    {
        cv::CVSpecManager cvSpecManager;
        cvSpecManager.addCVSpec(
            {.label       = CVLabel{"d1"},
             .type        = CVType::Distance,
             .atomIndices = {GlobalAtomIndex{0}, GlobalAtomIndex{1}}}
        );
        cvSpecManager.addCVSpec(
            {.label       = CVLabel{"d2"},
             .type        = CVType::Distance,
             .atomIndices = {GlobalAtomIndex{1}, GlobalAtomIndex{2}}}
        );
        return cvSpecManager;
    }
}   // namespace

/**
 * @brief the engine starts with an empty bias manager, so that it can be asked
 * for the biases also when no CVs are used
 */
TEST_F(TestSetup, engineHasAnEmptyBiasManagerBeforeTheCVSetup)
{
    const engine::EngineData engineData{*_settings};

    EXPECT_TRUE(engineData.biasManager->get_biasEntries().empty());
    EXPECT_TRUE(engineData.biasManager->get_cvRegistry().empty());
}

/**
 * @brief the setup creates all CVs and one bias entry per bias spec
 */
TEST_F(TestSetup, setupCVs)
{
    addAtom(_simulationBox, 0.0);
    addAtom(_simulationBox, 3.0);
    addAtom(_simulationBox, 7.0);

    cv::BiasSpecManager biasSpecManager;
    biasSpecManager.add(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        }
    );

    std::unique_ptr<cv::BiasManager> biasManagerPtr;
    setup::setupCVs(
        biasManagerPtr,
        _simulationBox,
        makeCVSpecs(),
        biasSpecManager
    );

    const auto &biasManager = *biasManagerPtr;

    // all CVs are created, also the one without a bias
    EXPECT_EQ(biasManager.get_cvRegistry().size(), 2);
    EXPECT_TRUE(biasManager.get_cvRegistry().contains(CVLabel{"d1"}));
    EXPECT_TRUE(biasManager.get_cvRegistry().contains(CVLabel{"d2"}));

    // in the order in which they were specified
    ASSERT_EQ(biasManager.get_cvEntries().size(), 2);
    EXPECT_EQ(biasManager.get_cvEntries()[0].label, CVLabel{"d1"});
    EXPECT_EQ(biasManager.get_cvEntries()[1].label, CVLabel{"d2"});

    ASSERT_EQ(biasManager.get_biasEntries().size(), 1);
    EXPECT_EQ(
        biasManager.get_biasEntries()[0].bias->getCVLabel(),
        CVLabel{"d1"}
    );
}

/**
 * @brief the biases of the setup act on the CVs the bias manager owns, so that
 * they stay valid after the setup and can be applied
 */
TEST_F(TestSetup, setupCVsBiasesAreUsable)
{
    addAtom(_simulationBox, 0.0);
    addAtom(_simulationBox, 3.0);
    addAtom(_simulationBox, 7.0);

    cv::BiasSpecManager biasSpecManager;
    biasSpecManager.add(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        }
    );

    std::unique_ptr<cv::BiasManager> biasManagerPtr;
    setup::CVSetup::setup(
        biasManagerPtr,
        _simulationBox,
        makeCVSpecs(),
        biasSpecManager
    );

    auto &biasManager = *biasManagerPtr;
    biasManager.apply(_simulationBox, _physicalData);

    // d1 = 3 A, target 2 A, k = 10 -> 0.5 * 10 * 1^2 = 5 kcal/mol
    EXPECT_NEAR(
        _physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol),
        5.0,
        1.0e-12
    );
    EXPECT_NEAR(
        std::get<Distance>(biasManager.get_cvEntries()[0].value)
            .numerical_value_in(angstrom),
        3.0,
        1.0e-12
    );
}

/**
 * @brief a bias on an unknown CV is reported as input error
 */
TEST_F(TestSetup, setupCVsUnknownCVOfABias)
{
    addAtom(_simulationBox, 0.0);
    addAtom(_simulationBox, 3.0);
    addAtom(_simulationBox, 7.0);

    cv::BiasSpecManager biasSpecManager;
    biasSpecManager.add(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"missing"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        }
    );

    std::unique_ptr<cv::BiasManager> biasManagerPtr;
    EXPECT_THROW_MSG(
        setup::CVSetup::setup(
            biasManagerPtr,
            _simulationBox,
            makeCVSpecs(),
            biasSpecManager
        ),
        exc::UserInputException,
        "harmonic bias: unknown CV label 'missing'"
    );
}

/**
 * @brief without any spec the bias manager stays empty
 */
TEST_F(TestSetup, setupCVsWithoutSpecs)
{
    std::unique_ptr<cv::BiasManager> biasManager;
    setup::CVSetup::setup(
        biasManager,
        _simulationBox,
        cv::CVSpecManager{},
        cv::BiasSpecManager{}
    );

    EXPECT_TRUE(biasManager->get_cvRegistry().empty());
    EXPECT_TRUE(biasManager->get_biasEntries().empty());
}
