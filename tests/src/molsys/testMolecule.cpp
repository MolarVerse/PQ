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

#include "testMolecule.hpp"

#include <gtest/gtest.h>

#include <vector>

#include "atom.hpp"
#include "atomView.hpp"
#include "mathUtilities.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

TEST_F(TestMolecule, calculateCenterOfMass)
{
    const Pos3D boxDimensions = linalg::Vec3D{10.0, 10.0, 10.0} * angstrom;
    const Pos3D centerOfMass =
        linalg::Vec3D{1.0 / 3.0, 1.0 / 2.0, 0.0} * angstrom;
    molsys::OrthorhombicBox box(boxDimensions);

    _molecule->calculateCenterOfMass(box);
    EXPECT_EQ(_molecule->get_molInfo()->get_centerOfMass(), centerOfMass);
}

TEST_F(TestMolecule, scaleAtoms)
{
    const linalg::tensor3D scale = diagonalMatrix(linalg::Vec3D{1.0, 2.0, 3.0});
    const auto             atomPosition1 =
        _molecule->getAtomPosition(MolecularAtomIndex{0});
    const auto atomPosition2 =
        _molecule->getAtomPosition(MolecularAtomIndex{1});
    const auto atomPosition3 =
        _molecule->getAtomPosition(MolecularAtomIndex{2});

    molsys::OrthorhombicBox box(
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    );

    _molecule->calculateCenterOfMass(box);

    const auto centerOfMassBeforeScaling =
        _molecule->get_molInfo()->get_centerOfMass();
    const auto shift = centerOfMassBeforeScaling * (diagonal(scale) - 1.0);

    _molecule->scale(scale, box);

    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{0}),
        (atomPosition1 + shift)
    );
    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{1}),
        (atomPosition2 + shift)
    );
    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{2}),
        (atomPosition3 + shift)
    );
}

TEST_F(TestMolecule, scaleAtomsWrapsIntoBox)
{
    const linalg::tensor3D scale = diagonalMatrix(linalg::Vec3D{0.5, 0.5, 0.5});

    molsys::OrthorhombicBox box({2.0 * angstrom, 2.0 * angstrom, 2.0 * angstrom}
    );

    _molecule->setAtomPosition(
        MolecularAtomIndex{0},
        linalg::Vec3D{0.9, 0.0, 0.0} * angstrom
    );
    _molecule->setAtomPosition(
        MolecularAtomIndex{1},
        linalg::Vec3D{-0.9, 0.0, 0.0} * angstrom
    );
    _molecule->setAtomPosition(
        MolecularAtomIndex{2},
        linalg::Vec3D{0.9, 0.1, 0.0} * angstrom
    );
    _molecule->calculateCenterOfMass(box);

    const auto centerOfMassBeforeScaling =
        _molecule->get_molInfo()->get_centerOfMass();
    const auto shift = centerOfMassBeforeScaling * (diagonal(scale) - 1.0);

    box.scaleBox(scale);
    _molecule->scale(scale, box);

    auto expectedPosition0 =
        Pos3D{0.9 * angstrom, 0.0 * angstrom, 0.0 * angstrom} + shift;
    auto expectedPosition1 =
        Pos3D{-0.9 * angstrom, 0.0 * angstrom, 0.0 * angstrom} + shift;
    auto expectedPosition2 =
        Pos3D{0.9 * angstrom, 0.1 * angstrom, 0.0 * angstrom} + shift;
    box.applyPBC(expectedPosition0);
    box.applyPBC(expectedPosition1);
    box.applyPBC(expectedPosition2);

    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{0}),
        expectedPosition0
    );
    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{1}),
        expectedPosition1
    );
    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{2}),
        expectedPosition2
    );
}

TEST_F(TestMolecule, scaleVelocityPreservesInternalVelocities)
{
    const linalg::tensor3D scale =
        diagonalMatrix(linalg::Vec3D{0.5, 0.25, 2.0});

    const auto relativeVelocity10 =
        _molecule->getAtomVelocity(MolecularAtomIndex{1}) -
        _molecule->getAtomVelocity(MolecularAtomIndex{0});
    const auto relativeVelocity20 =
        _molecule->getAtomVelocity(MolecularAtomIndex{2}) -
        _molecule->getAtomVelocity(MolecularAtomIndex{0});

    const auto centerOfMassVelocity =
        (1.0 * _molecule->getAtomVelocity(MolecularAtomIndex{0}) +
         2.0 * _molecule->getAtomVelocity(MolecularAtomIndex{1}) +
         3.0 * _molecule->getAtomVelocity(MolecularAtomIndex{2})) /
        6.0;

    _molecule->scaleVelocity(scale);

    const auto scaledCenterOfMassVelocity =
        (1.0 * _molecule->getAtomVelocity(MolecularAtomIndex{0}) +
         2.0 * _molecule->getAtomVelocity(MolecularAtomIndex{1}) +
         3.0 * _molecule->getAtomVelocity(MolecularAtomIndex{2})) /
        6.0;

    EXPECT_TRUE(
        utilities::compare(
            scaledCenterOfMassVelocity.numerical_value_in(angstrom / s),
            (scale * centerOfMassVelocity).numerical_value_in(angstrom / s),
            1e-12
        )
    );
    EXPECT_TRUE(
        utilities::compare(
            (_molecule->getAtomVelocity(MolecularAtomIndex{1}) -
             _molecule->getAtomVelocity(MolecularAtomIndex{0}))
                .numerical_value_in(angstrom / s),
            relativeVelocity10.numerical_value_in(angstrom / s),
            1e-12
        )
    );
    EXPECT_TRUE(
        utilities::compare(
            (_molecule->getAtomVelocity(MolecularAtomIndex{2}) -
             _molecule->getAtomVelocity(MolecularAtomIndex{0}))
                .numerical_value_in(angstrom / s),
            relativeVelocity20.numerical_value_in(angstrom / s),
            1e-12
        )
    );
}

TEST_F(TestMolecule, setAtomForceToZero)
{
    _molecule->setAtomForcesToZero();
    EXPECT_EQ(_molecule->getAtomForce(MolecularAtomIndex{0}), Force3D::zero());
    EXPECT_EQ(_molecule->getAtomForce(MolecularAtomIndex{1}), Force3D::zero());
    EXPECT_EQ(_molecule->getAtomForce(MolecularAtomIndex{2}), Force3D::zero());
}

TEST_F(TestMolecule, getNumberOfAtomTypes)
{
    EXPECT_EQ(_molecule->getNumberOfAtomTypes(), 2);
}

TEST_F(TestMolecule, getNumberOfAtomTypesCountsNonAdjacentDuplicates)
{
    molsys::Atom atom1;
    molsys::Atom atom2;
    molsys::Atom atom3;

    atom1.set_externalAtomType(ExtAtomType{1});
    atom2.set_externalAtomType(ExtAtomType{2});
    atom3.set_externalAtomType(ExtAtomType{1});

    molsys::SimulationBox box;
    box.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}},
         .atoms    = {atom1, atom2, atom3}}
    );

    EXPECT_EQ(box.getMolView(MoleculeIndex{0}).getNumberOfAtomTypes(), 2);
}

TEST_F(TestMolecule, moleculeTypeCountsNonAdjacentDuplicates)
{
    auto moleculeType = molsys::MoleculeType();

    moleculeType.add_atomTypes(AtomType{1});
    moleculeType.add_atomTypes(AtomType{2});
    moleculeType.add_atomTypes(AtomType{1});

    EXPECT_EQ(moleculeType.getNumberOfAtomTypes(), 2);
}

TEST_F(TestMolecule, getNumberOfAtomsIsDerivedFromAtoms)
{
    EXPECT_EQ(_molecule->get_molInfo()->get_numberOfAtoms(), 3);

    molsys::SimulationBox box;
    box.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}},
         .atoms =
             {molsys::Atom{}, molsys::Atom{}, molsys::Atom{}, molsys::Atom{}}}
    );
    box.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});

    EXPECT_EQ(
        box.getMolView(MoleculeIndex{0}).get_molInfo()->get_numberOfAtoms(),
        4
    );
    EXPECT_EQ(
        box.getMolView(MoleculeIndex{1}).get_molInfo()->get_numberOfAtoms(),
        0
    );
}

TEST_F(TestMolecule, getMolMassIsSumOfAtomMasses)
{
    EXPECT_DOUBLE_EQ(
        _molecule->getMolMass().numerical_value_in(g_per_mol),
        6.0
    );

    molsys::Atom atom1;
    molsys::Atom atom2;
    atom1.set_mass(6.0 * g_per_mol);
    atom2.set_mass(4.5 * g_per_mol);

    molsys::SimulationBox box;
    box.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = {atom1, atom2}}
    );

    EXPECT_DOUBLE_EQ(
        box.getMolView(MoleculeIndex{0})
            .getMolMass()
            .numerical_value_in(g_per_mol),
        10.5
    );
}

TEST_F(TestMolecule, getMolMassOfEmptyMoleculeIsZero)
{
    molsys::SimulationBox box;
    box.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});

    EXPECT_EQ(box.getMolView(MoleculeIndex{0}).getMolMass(), Mass::zero());
}

TEST_F(TestMolecule, getSmoothingFactor)
{
    _molecule->get_molInfo()->set_smoothingFactor(0.25);

    EXPECT_DOUBLE_EQ(
        _molecule->get_molInfo()->getSmoothingFactor().numerical_value_in(one),
        0.25
    );
}

TEST_F(TestMolecule, getSmoothingFactorThrowsIfNotSet)
{
    EXPECT_THROW_MSG(
        static_cast<void>(_molecule->get_molInfo()->getSmoothingFactor()),
        std::runtime_error,
        "Smoothing factor is not set for this molecule."
    );
}

TEST_F(TestMolecule, moleculeTypeGetNumberOfAtoms)
{
    auto moleculeType = molsys::MoleculeType();

    moleculeType.setNumberOfAtoms(5);

    EXPECT_EQ(moleculeType.getNumberOfAtoms(), 5);
}

TEST_F(TestMolecule, moleculeTypeGetNumberOfAtomsThrowsIfNotSet)
{
    const auto moleculeType = molsys::MoleculeType();

    EXPECT_THROW_MSG(
        static_cast<void>(moleculeType.getNumberOfAtoms()),
        std::runtime_error,
        "Number of atoms is not set for this molecule."
    );
}

TEST_F(TestMolecule, moleculeTypeChargeDefaultsToZero)
{
    EXPECT_EQ(molsys::MoleculeType().get_charge(), 0);
}

TEST_F(TestMolecule, scaleAtomsWithNonDiagonalSimSpaceTensor)
{
    const linalg::tensor3D scale(
        {1.0, 0.1, 0.0},
        {0.0, 1.2, 0.2},
        {0.0, 0.0, 0.9}
    );
    const auto atomPosition1 =
        _molecule->getAtomPosition(MolecularAtomIndex{0});
    const auto atomPosition2 =
        _molecule->getAtomPosition(MolecularAtomIndex{1});
    const auto atomPosition3 =
        _molecule->getAtomPosition(MolecularAtomIndex{2});

    molsys::OrthorhombicBox box(
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    );

    _molecule->calculateCenterOfMass(box);

    const auto centerOfMass = _molecule->get_molInfo()->get_centerOfMass();
    const auto shift        = scale * centerOfMass - centerOfMass;

    _molecule->scale(scale, box);

    EXPECT_TRUE(
        utilities::compare(
            _molecule->getAtomPosition(MolecularAtomIndex{0})
                .numerical_value_in(angstrom),
            (atomPosition1 + shift).numerical_value_in(angstrom),
            1e-12
        )
    );
    EXPECT_TRUE(
        utilities::compare(
            _molecule->getAtomPosition(MolecularAtomIndex{1})
                .numerical_value_in(angstrom),
            (atomPosition2 + shift).numerical_value_in(angstrom),
            1e-12
        )
    );
    EXPECT_TRUE(
        utilities::compare(
            _molecule->getAtomPosition(MolecularAtomIndex{2})
                .numerical_value_in(angstrom),
            (atomPosition3 + shift).numerical_value_in(angstrom),
            1e-12
        )
    );
}

TEST_F(TestMolecule, scaleVelocityWithNonDiagonalSimSpaceTensor)
{
    const linalg::tensor3D scale(
        {1.0, 0.1, 0.0},
        {0.0, 1.2, 0.2},
        {0.0, 0.0, 0.9}
    );

    const auto centerOfMassVelocity =
        (1.0 * _molecule->getAtomVelocity(MolecularAtomIndex{0}) +
         2.0 * _molecule->getAtomVelocity(MolecularAtomIndex{1}) +
         3.0 * _molecule->getAtomVelocity(MolecularAtomIndex{2})) /
        6.0;

    _molecule->scaleVelocity(scale);

    const auto scaledCenterOfMassVelocity =
        (1.0 * _molecule->getAtomVelocity(MolecularAtomIndex{0}) +
         2.0 * _molecule->getAtomVelocity(MolecularAtomIndex{1}) +
         3.0 * _molecule->getAtomVelocity(MolecularAtomIndex{2})) /
        6.0;

    EXPECT_TRUE(
        utilities::compare(
            scaledCenterOfMassVelocity.numerical_value_in(angstrom / s),
            (scale * centerOfMassVelocity).numerical_value_in(angstrom / s),
            1e-12
        )
    );
}

TEST_F(TestMolecule, atomViewsCoverTheAtomsOfTheMoleculeInOrder)
{
    std::vector<Mass> masses;
    for (const auto atom : _molecule->getAtomViews())
    {
        masses.push_back(atom.get_mass());
    }

    EXPECT_EQ(masses, _molecule->getAtomMasses());
    EXPECT_EQ(masses.size(), 3);
}

TEST_F(TestMolecule, atomViewByIndex)
{
    const Pos3D position = linalg::Vec3D{4.0, 5.0, 6.0} * angstrom;

    _molecule->getAtomView(MolecularAtomIndex{2}).set_position(position);

    EXPECT_EQ(_molecule->getAtomPosition(MolecularAtomIndex{2}), position);
    EXPECT_EQ(
        _molecule->getAtomPosition(MolecularAtomIndex{1}),
        linalg::Vec3D(1.0, 0.0, 0.0) * angstrom
    );
}

TEST_F(TestMolecule, constMolViewGivesConstAtomViews)
{
    const molsys::SimulationBox &simulationBox = _box;
    const auto molecule = simulationBox.getMolView(MoleculeIndex{0});

    std::vector<Mass> masses;
    for (const auto atom : molecule.getAtomViews())
    {
        ::testing::
            StaticAssertTypeEq<const molsys::ConstAtomView, decltype(atom)>();
        masses.push_back(atom.get_mass());
    }

    EXPECT_EQ(masses, molecule.getAtomMasses());

    const auto atom = molecule.getAtomView(MolecularAtomIndex{1});

    ::testing::StaticAssertTypeEq<const molsys::ConstAtomView, decltype(atom)>(
    );
    EXPECT_EQ(atom.get_mass(), 2.0 * g_per_mol);
}
