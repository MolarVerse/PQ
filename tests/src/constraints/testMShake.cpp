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
#include <memory>
#include <string>
#include <vector>

#include "atom.hpp"
#include "exceptions.hpp"
#include "mShake.hpp"
#include "mShakeReference.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

/**
 * @brief regression test for the M-SHAKE inner-loop bound (3-atom molecule).
 *
 * The (k, l) bond-pair inner loop in applyMShake used to be rectangular
 * ((nAtoms - 1)^2) instead of upper-triangular (n * (n - 1) / 2). For
 * nAtoms = 2 these coincide (1 == 1), so existing diatomic tests never
 * exercised the OOB read/write into the (nBonds, nBonds) mShakeMatrix
 * and the nBonds-sized bondsUnconstrained vector. nAtoms = 3 is the
 * smallest case that hits the bug: 4 inner iterations vs. 3 bonds, so
 * one element past the matrix and vector is touched per outer iteration.
 *
 * This test sets up a rigid equilateral triangular reference molecule,
 * stretches one bond in the molsys::SimulationBox copy, and runs
 * applyMShake. With the fixed UT loop bound, applyMShake must converge without
 * throwing.
 */
TEST(TestMShake, applyMShakeThreeAtomMolecule)
{
    // --- reference shape: equilateral triangle in the xy plane ---
    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.set_name("triangle");
    moltype.setNumberOfAtoms(3);

    auto refAtoms = std::vector<molsys::Atom>(3);
    // Atom::initMass (called from constraints::MShake::initMShakeReferences)
    // looks the mass up from a name table, so each reference atom needs a valid
    // element name.
    refAtoms[0].set_name("H");
    refAtoms[1].set_name("H");
    refAtoms[2].set_name("H");
    refAtoms[0].set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    refAtoms[1].set_position(linalg::Vec3D{1.0, 0.0, 0.0} * angstrom);
    refAtoms[2].set_position(
        linalg::Vec3D{0.5, std::numbers::sqrt3 / 2.0, 0.0} * angstrom
    );

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);

    auto mShake = constraints::MShake();
    mShake.addMShakeReference(mShakeRef);
    mShake.initMShake();   // builds the (3, 3) mShake inverse matrix

    // --- molsys::SimulationBox with one slightly-stretched triangle ---
    auto simBox = molsys::SimulationBox();

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    auto molecule = molsys::Molecule();
    molecule.set_moltype(MolType{1});

    const auto refPos0 = linalg::Vec3D(0.0, 0.0, 0.0) * angstrom;
    const auto refPos1 = linalg::Vec3D(1.0, 0.0, 0.0) * angstrom;
    const auto refPos2 =
        linalg::Vec3D(0.5, std::numbers::sqrt3 / 2.0, 0.0) * angstrom;

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();

    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(1.0 * g_per_mol);
    atom3->set_mass(1.0 * g_per_mol);

    // Stretch bond 0-1 by a small amount; M-SHAKE must pull atom 1
    // back along the bond to restore the rigid triangle. The
    // perturbation is intentionally small so the algorithm converges
    // well within the iteration bound.
    atom1->set_position(refPos0);
    atom2->set_position(linalg::Vec3D{1.0001, 0.0, 0.0} * angstrom);
    atom3->set_position(refPos2);

    atom1->set_positionOld(refPos0);
    atom2->set_positionOld(refPos1);
    atom3->set_positionOld(refPos2);

    atom1->set_velocity(Vel::zero());
    atom2->set_velocity(Vel::zero());
    atom3->set_velocity(Vel::zero());

    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);
    molecule.add_atoms(atom3);

    simBox.add_molecules(molecule);

    const auto maxIter   = 100;
    const auto tolerance = 1.0e-5;

    EXPECT_NO_THROW(mShake.applyMShake(simBox, maxIter, tolerance, 0.5 * fs));

    // After convergence the perturbed bond 0-1 must be back to the
    // reference length 1.0 within the requested tolerance.
    const auto pos0 = molecule.getAtomPosition(MolecularAtomIndex{0})
                          .numerical_value_in(angstrom);
    const auto pos1 = molecule.getAtomPosition(MolecularAtomIndex{1})
                          .numerical_value_in(angstrom);
    const auto bond01 = norm(pos1 - pos0);
    EXPECT_NEAR(bond01, 1.0, 1.0e-5);
}

/**
 * @brief M-RATTLE must remove the relative velocity along every bond of a
 * rigid water molecule (r_ij . (v_i - v_j) = 0), without changing the
 * total momentum.
 */
TEST(TestMShake, applyMRattleRemovesBondVelocities)
{
    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.set_name("water");
    moltype.setNumberOfAtoms(3);

    const auto names  = std::vector<std::string>{"O", "H", "H"};
    const auto refPos = std::vector<linalg::Vec3D>{
        {0.0, 0.0, 0.0},
        {0.585882, 0.756950, 0.0},
        {0.585882, -0.756950, 0.0}
    };

    auto refAtoms = std::vector<molsys::Atom>(3);
    for (size_t i = 0; i < 3; ++i)
    {
        refAtoms[i].set_name(names[i]);
        refAtoms[i].set_position(linalg::Vec3D{refPos[i]} * angstrom);
    }

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);

    auto mShake = constraints::MShake();
    mShake.addMShakeReference(mShakeRef);
    mShake.initMShake();

    auto simBox = molsys::SimulationBox();

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    auto molecule = molsys::Molecule();
    molecule.set_moltype(MolType{1});

    // same geometry as the reference, rotated and shifted
    const auto pos = std::vector<Pos3D>{
        linalg::Vec3D{10.0, 10.0, 10.0} * angstrom,
        linalg::Vec3D{10.0, 10.585882, 10.756950} * angstrom,
        linalg::Vec3D{10.0, 10.585882, 9.243050} * angstrom
    };
    const auto vel = std::vector<Vel3D>{
        linalg::Vec3D{0.3, -0.2, 0.1} * angstrom / s,
        linalg::Vec3D{-1.1, 2.0, 0.7} * angstrom / s,
        linalg::Vec3D{0.9, -1.4, -2.3} * angstrom / s,
    };

    auto atoms = std::vector<std::shared_ptr<molsys::Atom>>();
    for (size_t i = 0; i < 3; ++i)
    {
        auto atom = std::make_shared<molsys::Atom>();
        atom->set_name(names[i]);
        atom->initMass();
        atom->set_position(pos[i]);
        atom->set_velocity(vel[i]);
        molecule.add_atoms(atom);
        atoms.push_back(atom);
    }

    simBox.add_molecules(molecule);

    Momentum3D momentumBefore = Momentum::zero();
    for (const auto &atom : atoms)
    {
        momentumBefore += atom->get_mass() * atom->get_velocity();
    }

    mShake.applyMRattle(simBox);

    for (size_t i = 0; i < 2; ++i)
    {
        for (size_t j = i + 1; j < 3; ++j)
        {
            const auto bond =
                (atoms[i]->get_position() - atoms[j]->get_position())
                    .numerical_value_in(angstrom);
            const auto dVel =
                atoms[i]->get_velocity() - atoms[j]->get_velocity();
            EXPECT_NEAR(
                dot(bond, dVel.numerical_value_in(angstrom / s)),
                0.0,
                1.0e-10
            );
        }
    }

    Momentum3D momentumAfter = Momentum::zero();
    for (const auto &atom : atoms)
    {
        momentumAfter += atom->get_mass() * atom->get_velocity();
    }

    for (size_t k = 0; k < 3; ++k)
    {
        EXPECT_NEAR(
            momentumAfter[k].numerical_value_in(g_per_mol * angstrom / s),
            momentumBefore[k].numerical_value_in(g_per_mol * angstrom / s),
            1.0e-10
        );
    }
}

/**
 * @brief if the solver cannot reach tolerance within `shakeIterations` steps,
 * the routine must throw MShakeException rather than looping forever or
 * silently giving up.
 */
TEST(TestMShake, applyMShakeThrowsWhenIterationLimitTooSmall)
{
    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.set_name("triangle");
    moltype.setNumberOfAtoms(3);

    auto refAtoms = std::vector<molsys::Atom>(3);
    refAtoms[0].set_name("H");
    refAtoms[1].set_name("H");
    refAtoms[2].set_name("H");
    refAtoms[0].set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    refAtoms[1].set_position(linalg::Vec3D{1.0, 0.0, 0.0} * angstrom);
    refAtoms[2].set_position(
        linalg::Vec3D{0.5, std::numbers::sqrt3 / 2.0, 0.0} * angstrom
    );

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);

    auto mShake = constraints::MShake();
    mShake.addMShakeReference(mShakeRef);
    mShake.initMShake();

    auto simBox = molsys::SimulationBox();

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    auto molecule = molsys::Molecule();
    molecule.set_moltype(MolType{1});

    const auto refPos0 = linalg::Vec3D(0.0, 0.0, 0.0) * angstrom;
    const auto refPos1 = linalg::Vec3D(1.0, 0.0, 0.0) * angstrom;
    const auto refPos2 =
        linalg::Vec3D(0.5, std::numbers::sqrt3 / 2.0, 0.0) * angstrom;

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();
    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(1.0 * g_per_mol);
    atom3->set_mass(1.0 * g_per_mol);
    // Large perturbation so the solver cannot converge in 1 iteration.
    atom1->set_position(refPos0);
    atom2->set_position(linalg::Vec3D{1.5, 0.0, 0.0} * angstrom);
    atom3->set_position(refPos2);
    atom1->set_positionOld(refPos0);
    atom2->set_positionOld(refPos1);
    atom3->set_positionOld(refPos2);
    atom1->set_velocity(Vel::zero());
    atom2->set_velocity(Vel::zero());
    atom3->set_velocity(Vel::zero());
    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);
    molecule.add_atoms(atom3);
    simBox.add_molecules(molecule);

    const auto maxIter   = 1;
    const auto tolerance = -1.0;

    EXPECT_THROW_MSG(
        mShake.applyMShake(simBox, maxIter, tolerance, 0.5 * fs),
        exc::MShakeException,
        "M-Shake did not converge within 1 iterations for molecule type "
        "MolType(1)"
    );
}

/**
 * @brief a rigid triatomic has three M-Shake bonds, so molecule and bond
 * counts must differ; molecules of other types are not counted.
 */
TEST(TestMShake, countsMShakeMoleculesSeparatelyFromBonds)
{
    auto moltype = molsys::MoleculeType();
    moltype.set_moltype(MolType{1});
    moltype.set_name("triangle");
    moltype.setNumberOfAtoms(3);

    auto refAtoms = std::vector<molsys::Atom>(3);
    refAtoms[0].set_name("H");
    refAtoms[1].set_name("H");
    refAtoms[2].set_name("H");
    refAtoms[0].set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    refAtoms[1].set_position(linalg::Vec3D{1.0, 0.0, 0.0} * angstrom);
    refAtoms[2].set_position(
        linalg::Vec3D{0.5, std::numbers::sqrt3 / 2.0, 0.0} * angstrom
    );

    auto mShakeRef = constraints::MShakeReference();
    mShakeRef.setMoleculeType(moltype);
    mShakeRef.setAtoms(refAtoms);

    auto mShake = constraints::MShake();
    mShake.addMShakeReference(mShakeRef);
    mShake.initMShake();

    auto simBox = molsys::SimulationBox();

    for (const auto type : {MolType{1}, MolType{1}, MolType{2}})
    {
        auto molecule = molsys::Molecule();
        molecule.set_moltype(type);
        simBox.add_molecules(molecule);
    }

    EXPECT_EQ(mShake.calcNumberOfMShakeMolecules(simBox), 2);
    EXPECT_EQ(mShake.calcNumberOfBondConstraints(simBox), 6);
}
