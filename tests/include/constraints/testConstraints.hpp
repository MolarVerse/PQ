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

#ifndef TESTS__INCLUDE__CONSTRAINTS__TEST_CONSTRAINTS_HPP
#define TESTS__INCLUDE__CONSTRAINTS__TEST_CONSTRAINTS_HPP

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

#include "atom.hpp"
#include "bondConstraint.hpp"
#include "constraintSettings.hpp"
#include "constraints.hpp"
#include "enums/jobType.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "referenceSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"
#include "waterModelSettings.hpp"

/**
 * @class TestConstraints
 *
 * @brief Fixture for constraint tests.
 *
 */
class TestConstraints : public ::testing::Test
{
   protected:
    std::unique_ptr<molsys::SimulationBox>    _box;
    std::unique_ptr<constraints::Constraints> _constraints;

    void SetUp() override;

    /**
     * @brief adds the two bond constraints used by the fixture's molecules
     * to the given Constraints object
     *
     * @details Constraints owns its own bond constraint list, so a
     * freshly-constructed Constraints (e.g. with a different
     * ConstraintSettings instance) does not share the fixture's bond
     * constraints and needs them added explicitly via this helper.
     *
     * @param constraints
     */
    void _addDefaultBondConstraints(
        constraints::Constraints &constraints
    ) const;

    /**
     * @brief a box with one molecule of two atoms (masses 1 and 3) at
     * distance 1.1 Å along x, both with velocity (5, 5, 5) Å/s
     *
     * @return std::unique_ptr<molsys::SimulationBox>
     */
    [[nodiscard]] static std::unique_ptr<molsys::SimulationBox> _makeDimerBox();
    [[nodiscard]] static std::unique_ptr<molsys::SimulationBox> _makeTwoMoleculeDimerBox(
    );

    /**
     * @brief a box with one water-like molecule (masses 16, 1, 1), O-H 1 Å and
     * H-O-H 140°, constrained on all three distances
     *
     * @details a wide constraint triangle needs far more than 20 SHAKE or
     * RATTLE passes
     *
     * @param constraints gets the three bond constraints
     *
     * @return std::unique_ptr<molsys::SimulationBox>
     */
    [[nodiscard]] static std::unique_ptr<molsys::SimulationBox> _makeWideTriangleBox(
        constraints::Constraints &constraints
    );

    /**
     * @brief SHAKE settings finalized for mm-opt, so they carry the mm-opt
     * defaults of shake-iter and rattle-iter
     *
     * @return ConstraintSettings
     */
    [[nodiscard]] static ConstraintSettings _makeOptShakeSettings();
};

inline void TestConstraints::SetUp()
{
    auto molecule1 = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);
    atom3->set_position(linalg::Vec3D(2.0, 0.0, 0.0) * angstrom);
    atom1->set_velocity(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom / s);
    atom2->set_velocity(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom / s);
    atom3->set_velocity(linalg::Vec3D(2.0, 2.0, 2.0) * angstrom / s);
    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(1.0 * g_per_mol);
    atom3->set_mass(1.0 * g_per_mol);

    molecule1.add_atoms(atom1);
    molecule1.add_atoms(atom2);
    molecule1.add_atoms(atom3);

    auto molecule2 = molsys::Molecule();

    auto atom4 = std::make_shared<molsys::Atom>();
    auto atom5 = std::make_shared<molsys::Atom>();

    atom4->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom5->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);
    atom4->set_velocity(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom / s);
    atom5->set_velocity(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom / s);
    atom4->set_mass(1.0 * g_per_mol);
    atom5->set_mass(1.0 * g_per_mol);

    molecule2.add_atoms(atom4);
    molecule2.add_atoms(atom5);

    _box = std::make_unique<molsys::SimulationBox>();
    _box->add_molecules(molecule1);
    _box->add_molecules(molecule2);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _box->setBox(orthoBox, false);

    Settings settings;
    settings.constraintSettings.activateShakeByUser();
    _constraints =
        std::make_unique<constraints::Constraints>(settings.constraintSettings);

    _addDefaultBondConstraints(*_constraints);
}

inline void TestConstraints::_addDefaultBondConstraints(
    constraints::Constraints &constraints
) const
{
    auto bondConstraint1 = constraints::BondConstraint(
        &_box->get_molecules(MoleculeIndex{0}),
        &_box->get_molecules(MoleculeIndex{0}),
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        1.2 * angstrom
    );
    auto bondConstraint2 = constraints::BondConstraint(
        &_box->get_molecules(MoleculeIndex{0}),
        &(_box->get_molecules(MoleculeIndex{1})),
        MolecularAtomIndex{2},
        MolecularAtomIndex{1},
        1.3 * angstrom
    );

    constraints.addBondConstraint(bondConstraint1);
    constraints.addBondConstraint(bondConstraint2);
}

inline std::unique_ptr<molsys::SimulationBox> TestConstraints::_makeDimerBox()
{
    auto molecule = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
    atom2->set_position(linalg::Vec3D(2.1, 1.0, 1.0) * angstrom);
    atom1->set_velocity(linalg::Vec3D(5.0, 5.0, 5.0) * angstrom / s);
    atom2->set_velocity(linalg::Vec3D(5.0, 5.0, 5.0) * angstrom / s);
    atom1->set_mass(1.0 * g_per_mol);
    atom2->set_mass(3.0 * g_per_mol);

    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);

    auto simulationBox = std::make_unique<molsys::SimulationBox>();
    simulationBox->add_molecules(molecule);
    simulationBox->add_atoms(atom1);
    simulationBox->add_atoms(atom2);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simulationBox->setBox(orthoBox, false);

    return simulationBox;
}

/**
 * The dimer of _makeDimerBox with each atom in its own molecule.
 */
inline std::unique_ptr<molsys::SimulationBox> TestConstraints::
    _makeTwoMoleculeDimerBox()
{
    auto simulationBox = std::make_unique<molsys::SimulationBox>();

    const auto positions =
        std::vector<linalg::Vec3D>{{1.0, 1.0, 1.0}, {2.1, 1.0, 1.0}};
    const auto masses = std::vector<double>{1.0, 3.0};

    for (size_t index = 0; index < positions.size(); ++index)
    {
        auto molecule = molsys::Molecule();
        auto atom     = std::make_shared<molsys::Atom>();

        atom->set_position(positions[index] * angstrom);
        atom->set_velocity(linalg::Vec3D(5.0, 5.0, 5.0) * angstrom / s);
        atom->set_mass(masses[index] * g_per_mol);

        molecule.add_atoms(atom);
        simulationBox->add_molecules(molecule);
        simulationBox->add_atoms(atom);
    }

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simulationBox->setBox(orthoBox, false);

    for (auto molecule : simulationBox->getMolViews())
    {
        molecule.get_molInfo()->calculateCenterOfMass(*simulationBox->get_box()
        );
    }

    return simulationBox;
}

inline std::unique_ptr<molsys::SimulationBox> TestConstraints::
    _makeWideTriangleBox(constraints::Constraints &constraints)
{
    const auto halfAngle = 70.0 * std::numbers::pi / 180.0;
    const auto masses    = std::vector<double>{16.0, 1.0, 1.0};
    const auto positions = std::vector<linalg::Vec3D>{
        {5.0, 5.0, 5.0},
        {5.0 + std::cos(halfAngle), 5.0 + std::sin(halfAngle), 5.0},
        {5.0 + std::cos(halfAngle), 5.0 - std::sin(halfAngle), 5.0}
    };

    auto molecule = molsys::Molecule();
    auto atoms    = std::vector<std::shared_ptr<molsys::Atom>>();

    for (size_t index = 0; index < positions.size(); ++index)
    {
        auto atom = std::make_shared<molsys::Atom>();
        atom->set_position(positions[index] * angstrom);
        atom->set_velocity(Vel3D::zero());
        atom->set_force(Force3D::zero());
        atom->set_mass(masses[index] * g_per_mol);
        molecule.add_atoms(atom);
        atoms.push_back(atom);
    }

    auto simulationBox = std::make_unique<molsys::SimulationBox>();
    simulationBox->add_molecules(molecule);

    for (const auto &atom : atoms)
    {
        simulationBox->add_atoms(atom);
    }

    simulationBox->setBox(
        molsys::OrthorhombicBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        },
        false
    );

    auto *moleculePtr = &simulationBox->get_molecules(MoleculeIndex{0});

    for (const auto &[first, second] :
         std::vector<std::pair<size_t, size_t>>{{0, 1}, {0, 2}, {1, 2}})
    {
        constraints.addBondConstraint(
            constraints::BondConstraint(
                moleculePtr,
                moleculePtr,
                MolecularAtomIndex{first},
                MolecularAtomIndex{second},
                norm(positions[first] - positions[second]) * angstrom
            )
        );
    }

    constraints.calculateConstraintBondRefs(*simulationBox);

    return simulationBox;
}

inline ConstraintSettings TestConstraints::_makeOptShakeSettings()
{
    ConstraintSettings settings;
    settings.activateShakeByUser();

    ReferenceSettings  referenceSettings;
    WaterModelSettings waterModelSettings;
    settings.finalize(referenceSettings, waterModelSettings, JobType::MM_OPT);

    return settings;
}

#endif   // TESTS__INCLUDE__CONSTRAINTS__TEST_CONSTRAINTS_HPP
