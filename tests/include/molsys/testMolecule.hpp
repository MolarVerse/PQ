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

#ifndef TESTS__INCLUDE__MOLSYS__TEST_MOLECULE_HPP
#define TESTS__INCLUDE__MOLSYS__TEST_MOLECULE_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "molView.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

class TestMolecule : public ::testing::Test
{
   protected:
    molsys::SimulationBox            _box;
    std::unique_ptr<molsys::MolView> _molecule;

    void SetUp() override;
};

inline void TestMolecule::SetUp()
{
    molsys::Atom _atom1;
    molsys::Atom _atom2;
    molsys::Atom _atom3;

    _atom1.set_externalAtomType(ExtAtomType{1});
    _atom2.set_externalAtomType(ExtAtomType{2});
    _atom3.set_externalAtomType(ExtAtomType{2});

    _atom1.set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
    _atom2.set_position(linalg::Vec3D(1.0, 0.0, 0.0) * angstrom);
    _atom3.set_position(linalg::Vec3D(0.0, 1.0, 0.0) * angstrom);

    _atom1.set_velocity(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom / s);
    _atom2.set_velocity(linalg::Vec3D(1.0, 0.0, 0.0) * angstrom / s);
    _atom3.set_velocity(linalg::Vec3D(0.0, 1.0, 0.0) * angstrom / s);

    _atom1.set_force(linalg::Vec3D(0.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    _atom2.set_force(linalg::Vec3D(1.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    _atom3.set_force(linalg::Vec3D(0.0, 1.0, 0.0) * kcal_per_mol / angstrom);

    _atom1.set_mass(1.0 * g_per_mol);
    _atom2.set_mass(2.0 * g_per_mol);
    _atom3.set_mass(3.0 * g_per_mol);

    _box.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}},
         .atoms    = {_atom1, _atom2, _atom3}}
    );
    _molecule =
        std::make_unique<molsys::MolView>(_box.getMolView(MoleculeIndex{0}));
}

#endif   // TESTS__INCLUDE__MOLSYS__TEST_MOLECULE_HPP
