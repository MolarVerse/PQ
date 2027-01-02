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

#ifndef TESTS__INCLUDE__VIRIAL__TEST_VIRIAL_HPP
#define TESTS__INCLUDE__VIRIAL__TEST_VIRIAL_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "enums/jobType.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"
#include "virial.hpp"

class TestVirial : public ::testing::Test
{
   protected:
    std::unique_ptr<molsys::SimulationBox> _simBox;
    JobType                                _jobType;

    void SetUp() override;

    void TearDown() override;
};

inline void TestVirial::SetUp()
{
    _simBox = std::make_unique<molsys::SimulationBox>();

    molsys::Molecule molecule1{MolType{0}};

    molsys::Atom atom1;
    molsys::Atom atom2;

    atom1.set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2.set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);
    atom1.set_force(linalg::Vec3D(1.0, 1.0, 1.0) * kcal_per_mol / angstrom);
    atom2.set_force(linalg::Vec3D(1.0, 2.0, 3.0) * kcal_per_mol / angstrom);
    atom1.set_shiftVirial(
        linalg::tensor3D{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}} *
        kcal_per_mol
    );
    atom2.set_shiftVirial(
        linalg::tensor3D{{1.0, 0.0, 2.0}, {0.0, 2.0, 0.0}, {3.0, 0.0, 3.0}} *
        kcal_per_mol
    );
    molecule1.set_centerOfMass(
        Pos3D{1.0 * angstrom, 1.0 * angstrom, 1.0 * angstrom}
    );

    molsys::Molecule molecule2{MolType{0}};

    molsys::Atom atom3;

    atom3.set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom3.set_force(linalg::Vec3D(1.0, 1.0, 1.0) * kcal_per_mol / angstrom);
    atom3.set_shiftVirial(linalg::tensor3D{1.0} * kcal_per_mol);
    molecule2.set_centerOfMass(Pos3D{Pos::zero()});

    _simBox->addMolecule({.molecule = molecule1, .atoms = {atom1, atom2}});
    _simBox->addMolecule({.molecule = molecule2, .atoms = {atom3}});

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simBox->setBox(orthoBox, false);
}

inline void TestVirial::TearDown() {}

#endif
