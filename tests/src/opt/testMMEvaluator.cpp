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

#include <memory>

#include "atom.hpp"
#include "celllist.hpp"
#include "constraints.hpp"
#include "enums/virial.hpp"
#include "forceFieldClass.hpp"
#include "intraNonBonded.hpp"
#include "mmEvaluator.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potentialBruteForce.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace
{
    // Wire an opt::MMEvaluator with the minimum set of dependencies needed for
    // evaluate() to walk through all of its calls without throwing.
    void wireUp(opt::MMEvaluator& eval, molsys::CellList& cellList)
    {
        molsys::SimulationBox box;

        molsys::OrthorhombicBox orthoBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        };
        box.setBox(orthoBox, false);

        // One molecule with two atoms so the brute-force inter-molecular loop
        // simply has no pairs to iterate.
        auto mol = molsys::Molecule();

        auto atom1 = std::make_shared<molsys::Atom>();
        auto atom2 = std::make_shared<molsys::Atom>();
        atom1->set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
        atom2->set_position(linalg::Vec3D(1.0, 1.0, 1.0) * angstrom);
        atom1->set_force(
            linalg::Vec3D(0.5, 0.0, 0.0) * kcal_per_mol / angstrom
        );
        atom2->set_force(
            linalg::Vec3D(0.0, 0.5, 0.0) * kcal_per_mol / angstrom
        );
        atom1->set_mass(1.0 * g_per_mol);
        atom2->set_mass(1.0 * g_per_mol);

        mol.add_atoms(atom1);
        mol.add_atoms(atom2);

        box.add_molecules(mol);
        box.add_atoms(atom1);
        box.add_atoms(atom2);

        eval.setCellList(cellList);
        Settings settings;
        eval.setPotential(
            std::make_shared<pot::PotentialBruteForce>(settings.hybridSettings)
        );
        eval.setForceField(
            std::make_shared<ff::ForceField>(settings.hybridSettings)
        );

        settings.manostatSettings.set_virialByUser(VirialType::MOLECULAR);
    }
}   // namespace

TEST(TestMMEvaluator, cloneProducesMMEvaluatorInstance)
{
    Settings               settings;
    const opt::MMEvaluator src{settings};
    const auto             cloned = src.clone();
    ASSERT_NE(cloned, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<opt::MMEvaluator>(cloned), nullptr);
}

TEST(TestMMEvaluator, evaluateRunsWithMinimalDependencies)
{
    Settings                   settings;
    physicalData::PhysicalData physicalData;
    opt::MMEvaluator           eval{settings};
    molsys::CellList           cellList;
    wireUp(eval, cellList);
    molsys::SimulationBox          box;
    intraNonBonded::IntraNonBonded intraNonBonded;
    EXPECT_NO_THROW(eval.evaluate(physicalData, box, intraNonBonded));
}

TEST(TestMMEvaluator, evaluateZeroesForcesAtomically)
{
    // After evaluate(), the brute-force loop on a single molecule produces no
    // inter-molecular force contribution, and the cleared force buffer should
    // be (0, 0, 0) per atom.
    Settings         settings;
    opt::MMEvaluator eval{settings};
    molsys::CellList cellList;
    wireUp(eval, cellList);

    physicalData::PhysicalData     physicalData;
    intraNonBonded::IntraNonBonded intraNonBonded;

    // We can't reach the box pointer through opt::MMEvaluator's public API, so
    // re-wire a fresh evaluator with a known shared box and check the box.
    molsys::SimulationBox box;

    // Borrow the wired-up simulation box back from a fresh setup by re-wiring
    // a second evaluator on the same shared structures isn't trivial, so test
    // the post-condition via the evaluator's own evaluate() exit state.
    eval.evaluate(physicalData, box, intraNonBonded);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    box.setBox(orthoBox, false);

    auto molecule = molsys::Molecule();

    auto atom = std::make_shared<molsys::Atom>();
    atom->set_position(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom);
    atom->set_force(linalg::Vec3D(7.0, 7.0, 7.0) * kcal_per_mol / angstrom);
    atom->set_mass(1.0 * g_per_mol);
    molecule.add_atoms(atom);

    box.add_molecules(molecule);
    box.add_atoms(atom);

    Settings         settings2;
    opt::MMEvaluator eval2{settings2};
    molsys::CellList cellList2;
    eval2.setCellList(cellList2);
    eval2.setPotential(
        std::make_shared<pot::PotentialBruteForce>(settings.hybridSettings)
    );
    eval2.setForceField(
        std::make_shared<ff::ForceField>(settings.hybridSettings)
    );

    settings.manostatSettings.set_virialByUser(VirialType::MOLECULAR);

    eval2.evaluate(physicalData, box, intraNonBonded);

    EXPECT_EQ(box.getAtomsNew()[0].get_force(), Force3D::zero());
}
