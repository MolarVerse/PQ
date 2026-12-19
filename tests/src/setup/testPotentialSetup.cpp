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

#include "coulombReactionField.hpp"
#include "coulombShiftedPotential.hpp"
#include "coulombWolf.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "forceFieldSettings.hpp"
#include "guffNonCoulomb.hpp"
#include "lennardJonesPair.hpp"
#include "moleculeType.hpp"
#include "potentialBruteForce.hpp"
#include "potentialSettings.hpp"
#include "potentialSetup.hpp"
#include "strongTypes.hpp"
#include "testSetup.hpp"
#include "testUtils.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief setup the reaction-field Coulomb potential
 */
TEST_F(TestSetup, setupReactionFieldPotential)
{
    _settings->potentialSettings.set_coulombLRTypeByUser(
        CoulombLongRangeType::REACTION_FIELD
    );
    setup::PotentialSetup potentialSetup(*_settings, _simulationBox);

    _settings->potentialSettings.set_reactionFieldEpsilonByUser(80.0);
    pot::PotentialBruteForce potential(_settings->hybridSettings);
    EXPECT_NO_THROW(potentialSetup.setup(potential));
    test::checkType(
        potential.get_coulombPotential().get(),
        typeid(pot::CoulombReactionField)
    );

    _settings->potentialSettings.set_coulombLRTypeByUser(
        CoulombLongRangeType::SHIFTED
    );
}

/**
 * @brief setup the coulomb potential
 */
TEST_F(TestSetup, setupCoulombPotential)
{
    _settings->potentialSettings.set_coulombLRTypeByUser(
        CoulombLongRangeType::SHIFTED
    );
    setup::PotentialSetup    potentialSetup(*_settings, _simulationBox);
    pot::PotentialBruteForce potential(_settings->hybridSettings);
    potentialSetup.setupCoulomb(potential);

    test::checkType(
        potential.get_coulombPotential().get(),
        typeid(pot::CoulombShiftedPotential)
    );

    _settings->potentialSettings.set_coulombLRTypeByUser(
        CoulombLongRangeType::WOLF
    );
    setup::PotentialSetup potentialSetup2(*_settings, _simulationBox);
    potentialSetup2.setupCoulomb(potential);

    test::checkType(
        potential.get_coulombPotential().get(),
        typeid(pot::CoulombWolf)
    );
}

/**
 * @brief setup the non coulomb potential
 */
TEST_F(TestSetup, setupNonCoulombPotential)
{
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    pot::PotentialBruteForce potential(_settings->hybridSettings);
    potential.setNonCoulombPotential(
        std::make_unique<pot::ForceFieldNonCoulomb>()
    );
    setup::PotentialSetup potentialSetup(*_settings, _simulationBox);
    potentialSetup.setupNonCoulomb(potential);

    test::checkType(
        potential.get_nonCoulombPot().get(),
        typeid(pot::ForceFieldNonCoulomb)
    );

    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    setup::PotentialSetup potentialSetup2(*_settings, _simulationBox);
    potentialSetup2.setupNonCoulomb(potential);

    test::checkType(
        potential.get_nonCoulombPot().get(),
        typeid(pot::GuffNonCoulomb)
    );
}

/**
 * @brief setup the non coulomb pairs for force field non coulomb
 */
TEST_F(TestSetup, setupNonCoulombicPairs)
{
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    setup::PotentialSetup potentialSetup(*_settings, _simulationBox);

    auto molecule = molsys::MoleculeType(MolType{1});
    molecule.addExternalGlobalVDWType(ExtVdwType{0});
    molecule.addExternalGlobalVDWType(ExtVdwType{1});

    _simulationBox.addMoleculeType(molecule);

    pot::PotentialBruteForce potential(_settings->hybridSettings);
    potential.setNonCoulombPotential(
        std::make_unique<pot::ForceFieldNonCoulomb>()
    );

    EXPECT_THROW_MSG(
        potentialSetup.setupNonCoulombicPairs(potential),
        exc::ParameterFileException,
        "Not all self interacting non coulombics were set in the "
        "noncoulombics "
        "section of the parameter file"
    );

    auto nonCoulombPair1 = pot::LennardJonesPair(
        ExtVdwType{0},
        ExtVdwType{0},
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    auto nonCoulombPair2 = pot::LennardJonesPair(
        ExtVdwType{1},
        ExtVdwType{0},
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    auto nonCoulombPair3 = pot::LennardJonesPair(
        ExtVdwType{0},
        ExtVdwType{1},
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    auto nonCoulombPair4 = pot::LennardJonesPair(
        ExtVdwType{1},
        ExtVdwType{1},
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );

    pot::ForceFieldNonCoulomb nonCoulombPotential;
    nonCoulombPotential.addNonCoulombicPair(
        std::make_shared<pot::LennardJonesPair>(nonCoulombPair1)
    );
    nonCoulombPotential.addNonCoulombicPair(
        std::make_shared<pot::LennardJonesPair>(nonCoulombPair2)
    );
    nonCoulombPotential.addNonCoulombicPair(
        std::make_shared<pot::LennardJonesPair>(nonCoulombPair3)
    );
    nonCoulombPotential.addNonCoulombicPair(
        std::make_shared<pot::LennardJonesPair>(nonCoulombPair4)
    );

    potential.setNonCoulombPotential(
        std::make_unique<pot::ForceFieldNonCoulomb>(nonCoulombPotential)
    );
    setup::PotentialSetup potentialSetup2(*_settings, _simulationBox);

    EXPECT_NO_THROW(potentialSetup2.setupNonCoulombicPairs(potential));
}

/**
 * @brief dummy test for setupPotential - all single components are tested
 * individually - should not throw anything
 *
 */
TEST_F(TestSetup, setupPotential)
{
    pot::PotentialBruteForce potential(_settings->hybridSettings);
    EXPECT_NO_THROW(
        setup::setupPotential(*_settings, potential, _simulationBox)
    );

    potential.setNonCoulombPotential(
        std::make_unique<pot::ForceFieldNonCoulomb>()
    );
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    EXPECT_NO_THROW(
        setup::setupPotential(*_settings, potential, _simulationBox)
    );
}
