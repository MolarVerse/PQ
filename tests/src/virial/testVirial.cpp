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

#include "testVirial.hpp"

#include <gtest/gtest.h>

#include "enums/virial.hpp"
#include "manostatSettings.hpp"
#include "units/units.hpp"
#include "virial.hpp"

TEST_F(TestVirial, calculateVirial)
{
    const auto &molecule0 = _simBox->get_molecules(MoleculeIndex{0});
    const auto &molecule1 = _simBox->get_molecules(MoleculeIndex{1});

    const auto force_mol1_atom1 =
        molecule0.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol1_atom2 =
        molecule0.getAtomForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol2_atom1 =
        molecule1.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);

    const auto position_mol1_atom1 =
        molecule0.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);
    const auto position_mol1_atom2 =
        molecule0.getAtomPosition(MolecularAtomIndex{1})
            .numerical_value_in(angstrom);
    const auto position_mol2_atom1 =
        molecule1.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);

    const auto shiftForce_mol1_atom1 =
        molecule0.getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol);
    const auto shiftForce_mol1_atom2 =
        molecule0.getAtomShiftForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol);
    const auto shiftForce_mol2_atom1 =
        molecule1.getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol);

    const auto virial = force_mol1_atom1 * position_mol1_atom1 +
                        force_mol1_atom2 * position_mol1_atom2 +
                        force_mol2_atom1 * position_mol2_atom1 +
                        shiftForce_mol1_atom1 + shiftForce_mol1_atom2 +
                        shiftForce_mol2_atom1;

    const auto virialCalc = virial::calculateVirial(*_simBox);
    EXPECT_EQ(diagonal(virialCalc).numerical_value_in(kcal_per_mol), virial);
    EXPECT_EQ(
        _simBox->get_molecules(MoleculeIndex{0})
            .getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol),
        linalg::Vec3D{0}
    );
    EXPECT_EQ(
        _simBox->get_molecules(MoleculeIndex{0})
            .getAtomShiftForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol),
        linalg::Vec3D{0}
    );
    EXPECT_EQ(
        _simBox->get_molecules(MoleculeIndex{1})
            .getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol),
        linalg::Vec3D{0}
    );
}

TEST_F(TestVirial, atomicVirialHasNoIntramolecularCorrection)
{
    ManostatSettings manostatSettings;
    manostatSettings.set_virialByUser(VirialType::ATOMIC);
    EXPECT_EQ(
        virial::intraMolecularVirialCorrection(*_simBox, manostatSettings),
        linalg::tensor3D{0.0} * kcal_per_mol
    );
}

TEST_F(TestVirial, intramolecularCorrection)
{
    const auto &molecule0 = _simBox->get_molecules(MoleculeIndex{0});
    const auto &molecule1 = _simBox->get_molecules(MoleculeIndex{1});

    const auto force_mol1_atom1 =
        molecule0.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol1_atom2 =
        molecule0.getAtomForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol2_atom1 =
        molecule1.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);

    const auto position_mol1_atom1 =
        molecule0.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);
    const auto position_mol1_atom2 =
        molecule0.getAtomPosition(MolecularAtomIndex{1})
            .numerical_value_in(angstrom);
    const auto position_mol2_atom1 =
        molecule1.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);

    const auto shiftForce_mol1_atom1 =
        molecule0.getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol);
    const auto shiftForce_mol1_atom2 =
        molecule0.getAtomShiftForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol);
    const auto shiftForce_mol2_atom1 =
        molecule1.getAtomShiftForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol);

    auto virial = force_mol1_atom1 * position_mol1_atom1 +
                  force_mol1_atom2 * position_mol1_atom2 +
                  force_mol2_atom1 * position_mol2_atom1 +
                  shiftForce_mol1_atom1 + shiftForce_mol1_atom2 +
                  shiftForce_mol2_atom1;

    const auto virialCalc = virial::calculateVirial(*_simBox);

    EXPECT_EQ(diagonal(virialCalc).numerical_value_in(kcal_per_mol), virial);
}

TEST_F(TestVirial, calculateQMVirialWithNoQMAtomsIsZero)
{
    for (auto molecule : _simBox->getMolViews())
        molecule.get_molInfo()->deactivateMolecule();

    EXPECT_EQ(virial::calculateQMVirial(*_simBox), VirialPerMol::zero());
}

TEST_F(TestVirial, calculateQMVirialSumsOnlyQMAtomContributions)
{
    const auto &molecule0 = _simBox->get_molecules(MoleculeIndex{0});
    const auto &molecule1 = _simBox->get_molecules(MoleculeIndex{1});

    const auto force_mol1_atom1 =
        molecule0.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol1_atom2 =
        molecule0.getAtomForce(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol / angstrom);
    const auto force_mol2_atom1 =
        molecule1.getAtomForce(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol / angstrom);

    const auto position_mol1_atom1 =
        molecule0.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);
    const auto position_mol1_atom2 =
        molecule0.getAtomPosition(MolecularAtomIndex{1})
            .numerical_value_in(angstrom);
    const auto position_mol2_atom1 =
        molecule1.getAtomPosition(MolecularAtomIndex{0})
            .numerical_value_in(angstrom);

    // a QM-only jobType makes every atom a QM atom, so the expected virial
    // is the same tensor-product sum as the atomic virial, but WITHOUT any
    // shift-force contribution (calculateQMVirial does not add shift
    // forces)
    const auto virial = force_mol1_atom1 * position_mol1_atom1 +
                        force_mol1_atom2 * position_mol1_atom2 +
                        force_mol2_atom1 * position_mol2_atom1;

    EXPECT_EQ(
        diagonal(virial::calculateQMVirial(*_simBox))
            .numerical_value_in(kcal_per_mol),
        virial
    );
}

TEST_F(TestVirial, calculateMolecularVirial)
{
    ManostatSettings manostatSettings;
    manostatSettings.set_virialByUser(VirialType::MOLECULAR);

    const auto &molecule0 = _simBox->get_molecules(MoleculeIndex{0});
    const auto &molecule1 = _simBox->get_molecules(MoleculeIndex{1});

    const auto force_mol1_atom1 = molecule0.getAtomForce(MolecularAtomIndex{0});
    const auto force_mol1_atom2 = molecule0.getAtomForce(MolecularAtomIndex{1});
    const auto force_mol2_atom1 = molecule1.getAtomForce(MolecularAtomIndex{0});

    const auto position_mol1_atom1 =
        molecule0.getAtomPosition(MolecularAtomIndex{0});
    const auto position_mol1_atom2 =
        molecule0.getAtomPosition(MolecularAtomIndex{1});
    const auto position_mol2_atom1 =
        molecule1.getAtomPosition(MolecularAtomIndex{0});

    const auto centerOfMass_mol1 = molecule0.get_centerOfMass();
    const auto centerOfMass_mol2 = molecule1.get_centerOfMass();

    const auto virial =
        -force_mol1_atom1 * (position_mol1_atom1 - centerOfMass_mol1) -
        force_mol1_atom2 * (position_mol1_atom2 - centerOfMass_mol1) -
        force_mol2_atom1 * (position_mol2_atom1 - centerOfMass_mol2);

    const auto virialCalculated =
        virial::intraMolecularVirialCorrection(*_simBox, manostatSettings);

    EXPECT_EQ(diagonal(virialCalculated), virial);
}
