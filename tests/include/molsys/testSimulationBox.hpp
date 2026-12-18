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

#ifndef TESTS__INCLUDE__MOLSYS__TEST_SIMULATION_BOX_HPP
#define TESTS__INCLUDE__MOLSYS__TEST_SIMULATION_BOX_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

class TestSimulationBox : public ::testing::Test
{
   protected:
    std::unique_ptr<molsys::SimulationBox> _simulationBox;

    void SetUp() override;
};

inline void TestSimulationBox::SetUp()
{
    _simulationBox = std::make_unique<molsys::SimulationBox>();

    auto molecule1 = molsys::Molecule();
    auto molecule2 = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
    atom2->set_position(linalg::Vec3D(1.0, 0.0, 0.0) * angstrom);
    atom3->set_position(linalg::Vec3D(0.0, 1.0, 0.0) * angstrom);
    atom1->set_force(linalg::Vec3D(0.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    atom2->set_force(linalg::Vec3D(1.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    atom3->set_force(linalg::Vec3D(0.0, 1.0, 0.0) * kcal_per_mol / angstrom);
    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(2.0 * g_per_mol);
    atom3->set_mass(3.0 * g_per_mol);

    molecule1.set_moltype(MolType{1});
    molecule1.add_atoms(atom1);
    molecule1.add_atoms(atom2);
    molecule1.add_atoms(atom3);

    auto atom4 = std::make_shared<molsys::Atom>();
    auto atom5 = std::make_shared<molsys::Atom>();

    atom4->set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
    atom5->set_position(linalg::Vec3D(1.0, 0.0, 0.0) * angstrom);
    atom4->set_force(linalg::Vec3D(0.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    atom5->set_force(linalg::Vec3D(0.0, 0.0, 1.0) * kcal_per_mol / angstrom);
    atom4->set_mass(1.0 * g_per_mol);
    atom5->set_mass(2.0 * g_per_mol);

    molecule2.set_moltype(MolType{2});
    molecule2.add_atoms(atom4);
    molecule2.add_atoms(atom5);

    _simulationBox->add_molecules(molecule1);
    _simulationBox->add_molecules(molecule2);

    const auto moleculeType1 = molsys::MoleculeType(MolType{1});
    const auto moleculeType2 = molsys::MoleculeType(MolType{2});

    _simulationBox->add_moleculeTypes(moleculeType1);
    _simulationBox->add_moleculeTypes(moleculeType2);
    _simulationBox->add_atoms(atom1);
    _simulationBox->add_atoms(atom2);
    _simulationBox->add_atoms(atom3);
    _simulationBox->add_atoms(atom4);
    _simulationBox->add_atoms(atom5);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);
}

#endif   // TESTS__INCLUDE__MOLSYS__TEST_SIMULATION_BOX_HPP
