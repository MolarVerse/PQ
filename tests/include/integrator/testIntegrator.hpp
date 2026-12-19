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

#ifndef TESTS__INCLUDE__INTEGRATOR__TEST_INTEGRATOR_HPP
#define TESTS__INCLUDE__INTEGRATOR__TEST_INTEGRATOR_HPP

#include <gtest/gtest.h>

#include <memory>

#include "atom.hpp"
#include "integrator.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"
#include "velocityVerlet.hpp"

/**
 * class TestIntegrator
 *
 * @brief Fixture for integrator tests.
 *
 */
class TestIntegrator : public ::testing::Test
{
   protected:
    std::unique_ptr<integrator::Integrator> _integrator;
    std::unique_ptr<molsys::Molecule>       _molecule1;
    std::unique_ptr<molsys::SimulationBox>  _box;

    void SetUp() override;
};

inline void TestIntegrator::SetUp()
{
    _integrator = std::make_unique<integrator::VelocityVerlet>();

    _molecule1 = std::make_unique<molsys::Molecule>();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
    atom2->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);

    atom1->set_velocity(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom / s);
    atom2->set_velocity(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom / s);

    atom1->set_force(linalg::Vec3D(0.0, 0.0, 0.0) * kcal_per_mol / angstrom);
    atom2->set_force(linalg::Vec3D(1.0, 3.0, 5.0) * kcal_per_mol / angstrom);

    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(2.0 * g_per_mol);

    _molecule1->add_atoms(atom1);
    _molecule1->add_atoms(atom2);

    _box = std::make_unique<molsys::SimulationBox>();

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _box->setBox(orthoBox, false);

    _box->add_molecules(*_molecule1);
    _box->add_atoms(atom1);
    _box->add_atoms(atom2);
}

#endif   // TESTS__INCLUDE__INTEGRATOR__TEST_INTEGRATOR_HPP
