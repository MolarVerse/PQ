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

#ifndef TESTS__INCLUDE__CONSTRAINTS__TEST_BOND_CONSTRAINT_HPP
#define TESTS__INCLUDE__CONSTRAINTS__TEST_BOND_CONSTRAINT_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "bondConstraint.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

/**
 * @class TestBondConstraint
 *
 * @brief Fixture for bond constraint tests.
 *
 */
class TestBondConstraint : public ::testing::Test
{
   protected:
    std::unique_ptr<molsys::SimulationBox>       _box;
    std::unique_ptr<constraints::BondConstraint> _bondConstraint;
    Distance _targetBondLength = 1.2 * angstrom;

    void SetUp() override;
};

inline void TestBondConstraint::SetUp()
{
    auto molecule1 = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);

    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(2.0 * g_per_mol);

    atom1->set_velocity(Vel::zero());
    atom2->set_velocity(Vel::zero() + 1.0 * angstrom / s);

    molecule1.add_atoms(atom1);
    molecule1.add_atoms(atom2);

    _box = std::make_unique<molsys::SimulationBox>();
    _box->add_molecules(molecule1);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _box->setBox(orthoBox, false);

    _bondConstraint = std::make_unique<constraints::BondConstraint>(
        &_box->get_molecules(MoleculeIndex{0}),
        &_box->get_molecules(MoleculeIndex{0}),
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        _targetBondLength
    );
}

#endif   // TESTS__INCLUDE__CONSTRAINTS__TEST_BOND_CONSTRAINT_HPP
