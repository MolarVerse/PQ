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

#include "testConstraints.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

#include "distanceConstraint.hpp"
#include "enums/virial.hpp"
#include "exceptions.hpp"
#include "gmock/gmock.h"
#include "mShakeReference.hpp"
#include "moleculeType.hpp"
#include "physicalData.hpp"
#include "testSettings.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

/**
 * @brief tests calculation of all bond constraints ref bond lengths
 *
 */
TEST_F(TestConstraints, calcRefBondLengths)
{
    _constraints->calculateConstraintBondRefs(*_box);
    EXPECT_EQ(
        _constraints->getBondConstraints()[0].getShakeDistanceRef(),
        linalg::Vec3D(0.0, -1.0, -2.0) * angstrom
    );
    EXPECT_EQ(
        _constraints->getBondConstraints()[1].getShakeDistanceRef(),
        linalg::Vec3D(1.0, -2.0, -3.0) * angstrom
    );
}

/**
 * @brief test apply shake algorithm to all bond constraints
 *
 */
TEST_F(TestConstraints, applyShakeConverged)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 1000)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 1.0e-8)
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);
    _addDefaultBondConstraints(constraints);
    constraints.calculateConstraintBondRefs(*_box);

    EXPECT_NO_THROW(constraints.applyShake(*_box, 2.0 * fs));

    const auto molecule = _box->get_molecules(MoleculeIndex{0});
    EXPECT_THAT(
        molecule.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e-5),
            testing::DoubleNear(1.23167, 1e-5),
            testing::DoubleNear(1.46334, 1e-5)
        )
    );
    EXPECT_THAT(
        molecule.getAtomPosition(MolecularAtomIndex{1})
            .numerical_value_in(angstrom),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e-5),
            testing::DoubleNear(1.76833, 1e-5),
            testing::DoubleNear(2.53666, 1e-5)
        )
    );

    EXPECT_THAT(
        molecule.getAtomVelocity(MolecularAtomIndex{0})
            .numerical_value_in(angstrom / s),
        testing::ElementsAre(
            testing::DoubleNear(0.0, 1e10),
            testing::DoubleNear(1.15836e14, 1e10),
            testing::DoubleNear(2.31672e14, 1e10)
        )
    );
    EXPECT_THAT(
        molecule.getAtomVelocity(MolecularAtomIndex{1})
            .numerical_value_in(angstrom / s),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e10),
            testing::DoubleNear(1.0 - 1.15836e14, 1e10),
            testing::DoubleNear(1.0 - 2.31672e14, 1e10)
        )
    );
}

TEST_F(TestConstraints, applyShakeToPositionsKeepsVelocities)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);

    auto  simulationBox = _makeDimerBox();
    auto *molecule      = &simulationBox->get_molecules(MoleculeIndex{0});
    constraints.addBondConstraint(
        constraints::BondConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);

    constraints.applyShakeToPositions(*simulationBox);

    const auto distance = norm(
        molecule->getAtomPosition(MolecularAtomIndex{1}) -
        molecule->getAtomPosition(MolecularAtomIndex{0})
    );
    EXPECT_NEAR(distance.numerical_value_in(angstrom), 1.0, 1e-7);

    for (const auto &atom : simulationBox->getAtomsNew())
    {
        EXPECT_THAT(
            atom.get_velocity().numerical_value_in(angstrom / s),
            testing::ElementsAre(5.0, 5.0, 5.0)
        );
    }
}

TEST_F(TestConstraints, projectForcesRemovesTheBondComponent)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);

    auto  simulationBox = _makeDimerBox();
    auto *molecule      = &simulationBox->get_molecules(MoleculeIndex{0});
    constraints.addBondConstraint(
        constraints::BondConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.1 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);

    auto atoms = simulationBox->getAtomsNew();
    atoms[0].set_force(linalg::Vec3D(4.0, 2.0, 0.0) * kcal_per_mol / angstrom);
    atoms[1].set_force(linalg::Vec3D(0.0, 0.0, 0.0) * kcal_per_mol / angstrom);

    constraints.projectForces(*simulationBox);

    // the bond direction keeps the force that moves both atoms together
    EXPECT_THAT(
        atoms[0].get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e-9),
            testing::DoubleNear(2.0, 1e-9),
            testing::DoubleNear(0.0, 1e-9)
        )
    );
    EXPECT_THAT(
        atoms[1].get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(
            testing::DoubleNear(3.0, 1e-9),
            testing::DoubleNear(0.0, 1e-9),
            testing::DoubleNear(0.0, 1e-9)
        )
    );

    for (const auto &atom : atoms)
    {
        EXPECT_THAT(
            atom.get_velocity().numerical_value_in(angstrom / s),
            testing::ElementsAre(5.0, 5.0, 5.0)
        );
    }
}

TEST_F(TestConstraints, projectForcesWithMShakeKeepsTheMoleculeRigid)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config) { config.activateMShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);

    const auto positions = std::vector<Pos3D>{
        linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{1.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{0.5, std::numbers::sqrt3 / 2.0, 0.0} * angstrom
    };

    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.setNumberOfAtoms(3);

    auto refAtoms = std::vector<molsys::Atom>(3);
    auto molecule = molsys::Molecule();
    molecule.set_moltype(MolType{1});

    for (size_t index = 0; index < positions.size(); ++index)
    {
        refAtoms[index].set_name("H");
        refAtoms[index].set_position(positions[index]);

        auto atom = std::make_shared<molsys::Atom>();
        atom->set_name("H");
        atom->initMass();
        atom->set_position(positions[index]);
        atom->set_velocity(linalg::Vec3D(5.0, 5.0, 5.0) * angstrom / s);
        molecule.add_atoms(atom);
    }

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);
    constraints.addMShakeReference(mShakeRef);
    constraints.initMShake();

    auto simulationBox = molsys::SimulationBox();
    simulationBox.setBox(
        molsys::OrthorhombicBox{
            {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
        },
        false
    );
    simulationBox.add_molecules(molecule);

    auto &atoms = simulationBox.get_molecules(MoleculeIndex{0}).get_atoms();
    atoms[0]->set_force(linalg::Vec3D(1.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    atoms[1]->set_force(Force3D::zero());
    atoms[2]->set_force(Force3D::zero());
    for (const auto &atom : atoms)
    {
        simulationBox.add_atoms(atom);
    }

    constraints.projectForces(simulationBox);

    auto totalForce = Force3D::zero();
    for (size_t first = 0; first < atoms.size(); ++first)
    {
        totalForce += atoms[first]->get_force();

        for (size_t second = first + 1; second < atoms.size(); ++second)
        {
            const auto dForce =
                atoms[first]->get_force() - atoms[second]->get_force();
            const auto bond = positions[first] - positions[second];

            EXPECT_NEAR(
                dot(dForce, bond).numerical_value_in(kcal_per_mol),
                0.0,
                1e-9
            );
        }
    }

    EXPECT_THAT(
        totalForce.numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e-9),
            testing::DoubleNear(0.0, 1e-9),
            testing::DoubleNear(0.0, 1e-9)
        )
    );

    EXPECT_THAT(
        atoms[1]->get_velocity().numerical_value_in(angstrom / s),
        testing::ElementsAre(5.0, 5.0, 5.0)
    );
}

TEST_F(TestConstraints, applyStaticDistanceConstraintsIgnoresTheTimeTerm)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config)
                   { config.activateDistanceConstraintsByUser(); })
            .build();
    constraints::Constraints constraints(settings);

    auto  simulationBox = _makeDimerBox();
    auto *molecule      = &simulationBox->get_molecules(MoleculeIndex{0});
    constraints.addDistanceConstraint(
        constraints::DistanceConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom,
            1.0 * angstrom,
            10.0 * kcal_per_mol / angstrom2,
            5.0 * kcal_per_mol / angstrom2 / fs
        )
    );

    auto &atoms = simulationBox->get_molecules(MoleculeIndex{0}).get_atoms();
    for (const auto &atom : atoms)
    {
        atom->set_force(Force3D::zero());
    }

    physicalData::PhysicalData physicalData;
    constraints.applyStaticDistanceConstraints(*simulationBox, physicalData);

    EXPECT_NEAR(
        physicalData.get_upperDistanceConstraints().numerical_value_in(
            kcal_per_mol
        ),
        0.05,
        1e-12
    );
    EXPECT_EQ(
        physicalData.get_lowerDistanceConstraints(),
        EnergyPerMol::zero()
    );
    EXPECT_THAT(
        atoms[0]->get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(testing::DoubleNear(1.0, 1e-12), 0.0, 0.0)
    );
    EXPECT_THAT(
        atoms[1]->get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(testing::DoubleNear(-1.0, 1e-12), 0.0, 0.0)
    );
}

TEST_F(TestConstraints, applyStaticDistanceConstraintsWhenInactiveDoesNothing)
{
    const auto settings = testSettings::make<ConstraintSettings>().build();
    constraints::Constraints constraints(settings);

    auto  simulationBox = _makeDimerBox();
    auto *molecule      = &simulationBox->get_molecules(MoleculeIndex{0});
    constraints.addDistanceConstraint(
        constraints::DistanceConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom,
            1.0 * angstrom,
            10.0 * kcal_per_mol / angstrom2,
            0.0 * kcal_per_mol / angstrom2 / fs
        )
    );
    simulationBox->getAtomsNew()[0].set_force(Force3D::zero());

    physicalData::PhysicalData physicalData;
    constraints.applyStaticDistanceConstraints(*simulationBox, physicalData);

    EXPECT_EQ(
        physicalData.get_upperDistanceConstraints(),
        EnergyPerMol::zero()
    );
    EXPECT_EQ(simulationBox->getAtomsNew()[0].get_force(), Force3D::zero());
}

TEST_F(TestConstraints, applyDistanceConstraintsUsesTheTimeSinceStart)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config)
                   { config.activateDistanceConstraintsByUser(); })
            .build();
    constraints::Constraints constraints(settings);
    constraints.setStartTime(1.0 * fs);

    auto  simulationBox = _makeDimerBox();
    auto *molecule      = &simulationBox->get_molecules(MoleculeIndex{0});
    constraints.addDistanceConstraint(
        constraints::DistanceConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom,
            1.0 * angstrom,
            10.0 * kcal_per_mol / angstrom2,
            5.0 * kcal_per_mol / angstrom2 / fs
        )
    );

    for (auto &atom : simulationBox->getAtomsNew())
    {
        atom.set_force(Force3D::zero());
    }

    physicalData::PhysicalData physicalData;
    constraints
        .applyDistanceConstraints(*simulationBox, physicalData, 3.0 * fs);

    EXPECT_NEAR(
        physicalData.get_upperDistanceConstraints().numerical_value_in(
            kcal_per_mol
        ),
        0.1,
        1e-12
    );
    EXPECT_THAT(
        simulationBox->getAtomsNew()[0].get_force().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        testing::ElementsAre(testing::DoubleNear(2.0, 1e-12), 0.0, 0.0)
    );
}

TEST_F(TestConstraints, projectForcesWithoutShakeKeepsTheForces)
{
    const auto settings = testSettings::make<ConstraintSettings>().build();
    constraints::Constraints constraints(settings);

    auto  simulationBox = _makeDimerBox();
    auto &atoms = simulationBox->get_molecules(MoleculeIndex{0}).get_atoms();
    atoms[0]->set_force(linalg::Vec3D(4.0, 2.0, 0.0) * kcal_per_mol / angstrom);

    constraints.projectForces(*simulationBox);
    constraints.applyShakeToPositions(*simulationBox);

    EXPECT_THAT(
        atoms[0]->get_force().numerical_value_in(kcal_per_mol / angstrom),
        testing::ElementsAre(4.0, 2.0, 0.0)
    );
    EXPECT_THAT(
        atoms[1]->get_position().numerical_value_in(angstrom),
        testing::ElementsAre(2.1, 1.0, 1.0)
    );
}

TEST_F(TestConstraints, applyShakeToPositionsConvergesOnAWideTriangle)
{
    const auto mdSettings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    const auto optSettings = _makeOptShakeSettings();

    const auto displace = [](molsys::SimulationBox &simulationBox)
    {
        auto atoms = simulationBox.getAtomsNew();
        atoms[1].add_position(linalg::Vec3D(0.01, 0.0, 0.0) * angstrom);
        atoms[2].add_position(linalg::Vec3D(0.0, 0.01, 0.0) * angstrom);
    };

    constraints::Constraints mdConstraints(mdSettings);
    auto                     mdBox = _makeWideTriangleBox(mdConstraints);
    displace(*mdBox);

    EXPECT_THROW_MSG(
        mdConstraints.applyShakeToPositions(*mdBox),
        exc::ShakeException,
        "Shake algorithm did not converge for 3 bonds."
    );

    constraints::Constraints optConstraints(optSettings);
    auto                     optBox = _makeWideTriangleBox(optConstraints);
    displace(*optBox);

    EXPECT_NO_THROW(optConstraints.applyShakeToPositions(*optBox));

    for (const auto &bond : optConstraints.getBondConstraints())
    {
        EXPECT_NEAR(
            bond.calculateDistanceDelta(*optBox).numerical_value_in(angstrom2),
            0.0,
            1e-6
        );
    }
}

TEST_F(TestConstraints, projectForcesConvergesOnAWideTriangle)
{
    const auto optSettings = _makeOptShakeSettings();

    constraints::Constraints optConstraints(optSettings);
    auto simulationBox = _makeWideTriangleBox(optConstraints);
    auto atoms         = simulationBox->getAtomsNew();
    atoms[1].set_force(
        linalg::Vec3D(100.0, 0.0, 0.0) * kcal_per_mol / angstrom
    );
    atoms[2].set_force(
        linalg::Vec3D(0.0, 100.0, 0.0) * kcal_per_mol / angstrom
    );

    EXPECT_NO_THROW(optConstraints.projectForces(*simulationBox));

    for (const auto &[first, second] :
         std::vector<std::pair<std::ptrdiff_t, std::ptrdiff_t>>{
             {0, 1},
             {0, 2},
             {1, 2}
         })
    {
        const auto dAccel =
            atoms[first].get_force() / atoms[first].get_mass() -
            atoms[second].get_force() / atoms[second].get_mass();
        const auto bondVector =
            atoms[first].get_position() - atoms[second].get_position();

        EXPECT_NEAR(
            dot(dAccel, bondVector)
                .numerical_value_in(kcal_per_mol / g_per_mol),
            0.0,
            1e-5
        );
    }
}

/**
 * @brief test apply shake algorithm to all bond constraints and it does not
 * converge
 *
 */
TEST_F(TestConstraints, applyShakeNotConverged)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 10)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 0.0)
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);
    _addDefaultBondConstraints(constraints);
    constraints.calculateConstraintBondRefs(*_box);

    EXPECT_THROW_MSG(
        constraints.applyShake(*_box, 2.0 * fs),
        exc::ShakeException,
        "Shake algorithm did not converge for 2 bonds."
    );
}

/**
 * @brief test apply shake algorithm to all bond constraints and it does not
 * converge but is deactivated
 *
 */
TEST_F(TestConstraints, applyShakeNotConvergedDeactivated)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 10)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 0.0)
            .build();
    _constraints = std::make_unique<constraints::Constraints>(settings);
    _addDefaultBondConstraints(*_constraints);
    _constraints->calculateConstraintBondRefs(*_box);

    EXPECT_NO_THROW(_constraints->applyShake(*_box, 2.0 * fs));
}

/**
 * @brief test apply rattle algorithm to all bond constraints
 *
 */
TEST_F(TestConstraints, applyRattleConverged)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_rattleMaxIterByUser, 1000)
            .with(
                &ConstraintSettings::set_rattleToleranceByUser,
                1.0e-4 * g_per_mol / s
            )
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    _constraints = std::make_unique<constraints::Constraints>(settings);
    _addDefaultBondConstraints(*_constraints);
    _constraints->calculateConstraintBondRefs(*_box);

    EXPECT_NO_THROW(_constraints->applyRattle(*_box));

    const auto molecule = _box->get_molecules(MoleculeIndex{0});
    EXPECT_THAT(
        molecule.getAtomVelocity(MolecularAtomIndex{0})
            .numerical_value_in(angstrom / s),
        testing::ElementsAre(
            testing::DoubleNear(0.0, 1e-5),
            testing::DoubleNear(0.3, 1e-5),
            testing::DoubleNear(0.6, 1e-5)
        )
    );
    EXPECT_THAT(
        molecule.getAtomVelocity(MolecularAtomIndex{1})
            .numerical_value_in(angstrom / s),
        testing::ElementsAre(
            testing::DoubleNear(1.0, 1e-5),
            testing::DoubleNear(0.7, 1e-5),
            testing::DoubleNear(0.4, 1e-5)
        )
    );
}

/**
 * @brief test apply rattle algorithm to all bond constraints and it does not
 * converge
 *
 */
TEST_F(TestConstraints, applyRattleNotConverged)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_rattleMaxIterByUser, 10)
            .with(
                &ConstraintSettings::set_rattleToleranceByUser,
                MassPerTime::zero()
            )
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    _constraints = std::make_unique<constraints::Constraints>(settings);
    _addDefaultBondConstraints(*_constraints);
    _constraints->calculateConstraintBondRefs(*_box);

    EXPECT_THROW_MSG(
        _constraints->applyRattle(*_box),
        exc::ShakeException,
        "Rattle algorithm did not converge for 2 bonds."
    );
}

/**
 * @brief test apply rattle algorithm to all bond constraints and it does not
 * converge but is deactivated
 *
 */
TEST_F(TestConstraints, applyRattleNotConvergedDeactivated)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_rattleMaxIterByUser, 10)
            .with(
                &ConstraintSettings::set_rattleToleranceByUser,
                MassPerTime::zero()
            )
            .build();
    _constraints = std::make_unique<constraints::Constraints>(settings);
    _addDefaultBondConstraints(*_constraints);
    _constraints->calculateConstraintBondRefs(*_box);

    EXPECT_NO_THROW(_constraints->applyRattle(*_box));
}

/**
 * SHAKE gives atom 1 the impulse dp over half a step, so the atomic virial is
 * r_12 (x) dp / dt with r_12 the bond vector before SHAKE.
 */
TEST_F(TestConstraints, calculateVirialAfterShakeInOneMolecule)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 1000)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 1.0e-10)
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    auto  simulationBox = _makeDimerBox();
    auto &molecule      = simulationBox->get_molecules(MoleculeIndex{0});

    constraints::Constraints constraints(settings);
    constraints.addBondConstraint(
        constraints::BondConstraint(
            &molecule,
            &molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto bondVector = molecule.getAtomPosition(MolecularAtomIndex{0}) -
                            molecule.getAtomPosition(MolecularAtomIndex{1});
    const auto velocityBefore = molecule.getAtomVelocity(MolecularAtomIndex{0});
    const auto timeStep       = 2.0 * fs;

    constraints.applyShake(*simulationBox, timeStep);
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto impulse =
        molecule.getAtomMass(MolecularAtomIndex{0}) *
        (molecule.getAtomVelocity(MolecularAtomIndex{0}) - velocityBefore);
    auto expected  = VirialPerMol::zero();
    expected      += tensorProduct(bondVector, impulse) / timeStep;

    const auto atomic = constraints.calculateVirial(
        *simulationBox,
        VirialType::ATOMIC,
        timeStep
    );
    const auto molecular = constraints.calculateVirial(
        *simulationBox,
        VirialType::MOLECULAR,
        timeStep
    );

    EXPECT_NE(expected[0][0].numerical_value_in(kcal_per_mol), 0.0);

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                atomic[row][col].numerical_value_in(kcal_per_mol),
                expected[row][col].numerical_value_in(kcal_per_mol),
                1e-9 * std::abs(expected[0][0].numerical_value_in(kcal_per_mol))
            );
            EXPECT_EQ(
                molecular[row][col].numerical_value_in(kcal_per_mol),
                0.0
            );
        }
    }
}

/**
 * A bond between two molecules counts for the molecular virial with the
 * vector between the centers of mass.
 */
TEST_F(TestConstraints, calculateVirialAfterShakeBetweenMolecules)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 1000)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 1.0e-10)
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    auto simulationBox = _makeTwoMoleculeDimerBox();

    constraints::Constraints constraints(settings);
    constraints.addBondConstraint(
        constraints::BondConstraint(
            &simulationBox->get_molecules(MoleculeIndex{0}),
            &simulationBox->get_molecules(MoleculeIndex{1}),
            MolecularAtomIndex{0},
            MolecularAtomIndex{0},
            1.0 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto centerOfMassVector =
        simulationBox->get_molecules(MoleculeIndex{0}).get_centerOfMass() -
        simulationBox->get_molecules(MoleculeIndex{1}).get_centerOfMass();
    const auto velocityBefore = simulationBox->get_molecules(MoleculeIndex{0})
                                    .getAtomVelocity(MolecularAtomIndex{0});
    const auto timeStep = 2.0 * fs;

    constraints.applyShake(*simulationBox, timeStep);
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto impulse = simulationBox->get_molecules(MoleculeIndex{0})
                             .getAtomMass(MolecularAtomIndex{0}) *
                         (simulationBox->get_molecules(MoleculeIndex{0})
                              .getAtomVelocity(MolecularAtomIndex{0}) -
                          velocityBefore);
    auto expected  = VirialPerMol::zero();
    expected      += tensorProduct(centerOfMassVector, impulse) / timeStep;

    const auto molecular = constraints.calculateVirial(
        *simulationBox,
        VirialType::MOLECULAR,
        timeStep
    );

    EXPECT_NE(expected[0][0].numerical_value_in(kcal_per_mol), 0.0);

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                molecular[row][col].numerical_value_in(kcal_per_mol),
                expected[row][col].numerical_value_in(kcal_per_mol),
                1e-9 * std::abs(expected[0][0].numerical_value_in(kcal_per_mol))
            );
        }
    }
}

/**
 * Each step starts from zero: a second SHAKE on a bond that already has its
 * length adds no virial.
 */
TEST_F(TestConstraints, calculateVirialStartsFromZeroEachStep)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 1000)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 1.0e-10)
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    auto  simulationBox = _makeDimerBox();
    auto &molecule      = simulationBox->get_molecules(MoleculeIndex{0});

    constraints::Constraints constraints(settings);
    constraints.addBondConstraint(
        constraints::BondConstraint(
            &molecule,
            &molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);
    constraints.applyShake(*simulationBox, 2.0 * fs);

    constraints.calculateConstraintBondRefs(*simulationBox);
    constraints.applyShake(*simulationBox, 2.0 * fs);
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto atomic = constraints.calculateVirial(
        *simulationBox,
        VirialType::ATOMIC,
        2.0 * fs
    );

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            EXPECT_EQ(atomic[row][col].numerical_value_in(kcal_per_mol), 0.0);
        }
    }
}

/**
 * SHAKE and RATTLE of the same step add their impulses on one bond.
 */
TEST_F(TestConstraints, calculateVirialSumsShakeAndRattle)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .with(&ConstraintSettings::set_shakeMaxIterByUser, 1000)
            .with(&ConstraintSettings::set_shakeToleranceByUser, 1.0e-10)
            .with(&ConstraintSettings::set_rattleMaxIterByUser, 1000)
            .with(
                &ConstraintSettings::set_rattleToleranceByUser,
                1.0e-10 * g_per_mol / s
            )
            .apply([](auto &config) { config.activateShakeByUser(); })
            .build();
    auto  simulationBox = _makeDimerBox();
    auto &molecule      = simulationBox->get_molecules(MoleculeIndex{0});

    constraints::Constraints constraints(settings);
    constraints.addBondConstraint(
        constraints::BondConstraint(
            &molecule,
            &molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            1.0 * angstrom
        )
    );
    constraints.calculateConstraintBondRefs(*simulationBox);

    const auto bondVector = molecule.getAtomPosition(MolecularAtomIndex{0}) -
                            molecule.getAtomPosition(MolecularAtomIndex{1});
    const auto mass     = molecule.getAtomMass(MolecularAtomIndex{0});
    const auto timeStep = 2.0 * fs;

    const auto velocityBeforeShake =
        molecule.getAtomVelocity(MolecularAtomIndex{0});
    constraints.applyShake(*simulationBox, timeStep);
    const auto shakeImpulse =
        mass *
        (molecule.getAtomVelocity(MolecularAtomIndex{0}) - velocityBeforeShake);
    constraints.calculateConstraintBondRefs(*simulationBox);
    const auto newBondVector = molecule.getAtomPosition(MolecularAtomIndex{0}) -
                               molecule.getAtomPosition(MolecularAtomIndex{1});

    molecule.setAtomVelocity(
        MolecularAtomIndex{0},
        linalg::Vec3D(1.0e13, 0.0, 0.0) * angstrom / s
    );
    const auto velocityBeforeRattle =
        molecule.getAtomVelocity(MolecularAtomIndex{0});
    constraints.applyRattle(*simulationBox);
    const auto rattleImpulse =
        mass * (molecule.getAtomVelocity(MolecularAtomIndex{0}) -
                velocityBeforeRattle);

    const auto expected = (tensorProduct(bondVector, shakeImpulse) +
                           tensorProduct(newBondVector, rattleImpulse)) /
                          timeStep;
    const auto atomic = constraints.calculateVirial(
        *simulationBox,
        VirialType::ATOMIC,
        timeStep
    );

    const auto scale =
        std::abs(expected[0][0].numerical_value_in(kcal_per_mol));
    EXPECT_GT(scale, 0.0);

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                atomic[row][col].numerical_value_in(kcal_per_mol),
                expected[row][col].numerical_value_in(kcal_per_mol),
                1e-9 * scale
            );
        }
    }
}

/**
 * The M-SHAKE impulses sum to zero, so the virial does not depend on the
 * origin; only the M-SHAKE molecule counts, and only for the atomic virial.
 */
TEST_F(TestConstraints, calculateVirialAfterMShake)
{
    const auto settings =
        testSettings::make<ConstraintSettings>()
            .apply([](auto &config) { config.activateMShakeByUser(); })
            .build();
    constraints::Constraints constraints(settings);

    const auto positions = std::vector<Pos3D>{
        linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{1.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{0.5, std::numbers::sqrt3 / 2.0, 0.0} * angstrom
    };
    const auto shift = std::vector<Pos3D>{
        linalg::Vec3D{0.02, 0.0, 0.01} * angstrom,
        linalg::Vec3D{-0.03, 0.02, 0.0} * angstrom,
        linalg::Vec3D{0.0, -0.02, 0.01} * angstrom
    };

    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.setNumberOfAtoms(3);

    auto refAtoms = std::vector<molsys::Atom>(3);
    auto molecule = molsys::Molecule();
    molecule.set_moltype(MolType{1});

    for (size_t index = 0; index < positions.size(); ++index)
    {
        refAtoms[index].set_name("H");
        refAtoms[index].set_position(positions[index]);

        auto atom = std::make_shared<molsys::Atom>();
        atom->set_name("H");
        atom->initMass();
        const Pos3D offset = linalg::Vec3D{5.0, 5.0, 5.0} * angstrom;
        atom->set_positionOld(positions[index] + offset);
        atom->set_position(positions[index] + offset + shift[index]);
        atom->set_velocity(Vel3D::zero());
        molecule.add_atoms(atom);
    }

    auto other = molsys::Molecule();
    other.set_moltype(MolType{2});
    auto lone = std::make_shared<molsys::Atom>();
    lone->set_name("H");
    lone->initMass();
    lone->set_position(linalg::Vec3D(8.0, 8.0, 8.0) * angstrom);
    lone->set_positionOld(lone->get_position());
    lone->set_velocity(Vel3D::zero());
    other.add_atoms(lone);

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);
    constraints.addMShakeReference(mShakeRef);
    constraints.initMShake();

    auto simulationBox = molsys::SimulationBox();
    simulationBox.setBox(
        molsys::OrthorhombicBox{
            {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
        },
        false
    );
    simulationBox.add_molecules(molecule);
    simulationBox.add_molecules(other);
    for (const auto &atom :
         simulationBox.get_molecules(MoleculeIndex{0}).get_atoms())
        simulationBox.add_atoms(atom);
    simulationBox.add_atoms(lone);

    const auto timeStep = 1.0 * fs;
    constraints.applyShake(simulationBox, timeStep);

    auto expected = VirialPerMol::zero();
    for (const auto &atom :
         simulationBox.get_molecules(MoleculeIndex{0}).get_atoms())
    {
        expected += tensorProduct(
                        atom->get_positionOld(),
                        atom->get_mass() * atom->get_velocity()
                    ) /
                    timeStep;
    }

    const auto atomic = constraints.calculateVirial(
        simulationBox,
        VirialType::ATOMIC,
        timeStep
    );
    const auto molecular = constraints.calculateVirial(
        simulationBox,
        VirialType::MOLECULAR,
        timeStep
    );

    const auto scale =
        std::abs(expected[0][0].numerical_value_in(kcal_per_mol));
    EXPECT_GT(scale, 0.0);

    for (size_t row = 0; row < 3; ++row)
    {
        for (size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                atomic[row][col].numerical_value_in(kcal_per_mol),
                expected[row][col].numerical_value_in(kcal_per_mol),
                1e-6 * scale
            );
            EXPECT_EQ(
                molecular[row][col].numerical_value_in(kcal_per_mol),
                0.0
            );
        }
    }
}
