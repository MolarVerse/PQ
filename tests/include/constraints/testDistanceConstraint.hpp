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

#ifndef TESTS__INCLUDE__CONSTRAINTS__TEST_DISTANCE_CONSTRAINT_HPP
#define TESTS__INCLUDE__CONSTRAINTS__TEST_DISTANCE_CONSTRAINT_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "distanceConstraint.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

/**
 * @class TestDistanceConstraint
 *
 * @brief Fixture for distance constraint tests.
 *
 */
class TestDistanceConstraint : public ::testing::Test
{
   protected:
    std::unique_ptr<molsys::SimulationBox>           _box;
    std::unique_ptr<constraints::DistanceConstraint> _distanceConstraint;

    // point into the atoms of _box, which are not reallocated after SetUp
    molsys::Atom *_atom1 = nullptr;
    molsys::Atom *_atom2 = nullptr;

    Distance             _lowerDistance  = 1.0 * angstrom;
    Distance             _upperDistance  = 3.0 * angstrom;
    ForceConstant        _springConstant = 10.0 * kcal_per_mol / angstrom2;
    ForceConstantPerTime _dSpringConstantDt =
        0.0 * kcal_per_mol / angstrom2 / s;

    void SetUp() override;
};

inline void TestDistanceConstraint::SetUp()
{
    molsys::Molecule molecule1{MolType{0}};

    molsys::Atom atom1;
    molsys::Atom atom2;

    atom1.set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2.set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);

    atom1.set_force(Force3D::zero());
    atom2.set_force(Force3D::zero());

    _box = std::make_unique<molsys::SimulationBox>();
    _box->addMolecule({.molecule = molecule1, .atoms = {atom1, atom2}});

    _atom1 = _box->get_atoms().data();
    _atom2 = &_box->get_atoms()[1];

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _box->setBox(orthoBox, false);

    _distanceConstraint = std::make_unique<constraints::DistanceConstraint>(
        _box->getMolView(MoleculeIndex{0}),
        _box->getMolView(MoleculeIndex{0}),
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        _lowerDistance,
        _upperDistance,
        _springConstant,
        _dSpringConstantDt
    );
}

#endif   // TESTS__INCLUDE__CONSTRAINTS__TEST_DISTANCE_CONSTRAINT_HPP
