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

#include <vector>

#include "angleForceField.hpp"
#include "angleType.hpp"
#include "bondForceField.hpp"
#include "bondType.hpp"
#include "dihedralForceField.hpp"
#include "dihedralType.hpp"
#include "forceFieldSettings.hpp"
#include "forceFieldSetup.hpp"
#include "molecule.hpp"
#include "settings.hpp"
#include "strongTypes.hpp"
#include "testSetup.hpp"
#include "units/units.hpp"

/**
 * @brief test setupBonds function
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupBonds)
{
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});
    auto mol2 = _simulationBox.getMolView(MoleculeIndex{1});

    auto bond1 = ff::BondForceField(
        mol1,
        mol2,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{0}
    );
    auto bond2 = ff::BondForceField(
        mol1,
        mol1,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{1}
    );
    auto bond3 = ff::BondForceField(
        mol1,
        mol2,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{0}
    );

    _forceField->addBond(bond1);
    _forceField->addBond(bond2);
    _forceField->addBond(bond3);

    auto bondType1 = ff::BondType(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 1.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    auto bondType2 = ff::BondType(
        BondId{1},
        BondParams{
            .equilibrium   = 2.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );

    _forceField->addBondType(bondType1);
    _forceField->addBondType(bondType2);

    auto setup = setup::ForceFieldSetup(*_settings, *_forceField);
    setup.setupBonds();

    const auto &bonds = _forceField->get_bonds();

    EXPECT_EQ(bonds[0].getType(), BondId{0});
    EXPECT_EQ(bonds[0].getParams().equilibrium, 1.0 * angstrom);
    EXPECT_EQ(
        bonds[0].getParams().forceConstant,
        1.0 * kcal_per_mol / angstrom / angstrom
    );

    EXPECT_EQ(bonds[1].getType(), BondId{1});
    EXPECT_EQ(bonds[1].getParams().equilibrium, 2.0 * angstrom);
    EXPECT_EQ(
        bonds[1].getParams().forceConstant,
        2.0 * kcal_per_mol / angstrom / angstrom
    );

    EXPECT_EQ(bonds[2].getType(), BondId{0});
    EXPECT_EQ(bonds[2].getParams().equilibrium, 1.0 * angstrom);
    EXPECT_EQ(
        bonds[2].getParams().forceConstant,
        1.0 * kcal_per_mol / angstrom / angstrom
    );

    EXPECT_EQ(_forceField->get_bondTypes().size(), 0);
}

/**
 * @brief test setupAngles function
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupAngles)
{
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});
    auto mol2 = _simulationBox.getMolView(MoleculeIndex{1});

    auto angle1 = ff::AngleForceField(
        {mol1, mol2, mol2},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{0}
    );
    auto angle2 = ff::AngleForceField(
        {mol1, mol1, mol2},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{1}
    );
    auto angle3 = ff::AngleForceField(
        {mol1, mol2, mol2},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{0}
    );

    _forceField->addAngle(angle1);
    _forceField->addAngle(angle2);
    _forceField->addAngle(angle3);

    auto angleType1 = ff::AngleType(
        AngleId{0},
        AngleParams{
            .equilibrium   = 1.0 * rad,
            .forceConstant = 1.0 * kcal_per_mol / rad / rad
        }
    );
    auto angleType2 = ff::AngleType(
        AngleId{1},
        AngleParams{
            .equilibrium   = 2.0 * rad,
            .forceConstant = 2.0 * kcal_per_mol / rad / rad
        }
    );

    _forceField->addAngleType(angleType1);
    _forceField->addAngleType(angleType2);

    auto setup = setup::ForceFieldSetup(*_settings, *_forceField);
    setup.setupAngles();

    const auto &angles = _forceField->get_angles();

    EXPECT_EQ(angles[0].getType(), AngleId{0});
    EXPECT_EQ(angles[0].getParams().equilibrium, 1.0 * rad);
    EXPECT_EQ(
        angles[0].getParams().forceConstant,
        1.0 * kcal_per_mol / rad / rad
    );

    EXPECT_EQ(angles[1].getType(), AngleId{1});
    EXPECT_EQ(angles[1].getParams().equilibrium, 2.0 * rad);
    EXPECT_EQ(
        angles[1].getParams().forceConstant,
        2.0 * kcal_per_mol / rad / rad
    );

    EXPECT_EQ(angles[2].getType(), AngleId{0});
    EXPECT_EQ(angles[2].getParams().equilibrium, 1.0 * rad);
    EXPECT_EQ(
        angles[2].getParams().forceConstant,
        1.0 * kcal_per_mol / rad / rad
    );

    EXPECT_EQ(_forceField->get_angleTypes().size(), 0);
}

/**
 * @brief test setupDihedrals function
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupDihedrals)
{
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});
    auto mol2 = _simulationBox.getMolView(MoleculeIndex{1});

    auto dihedral1 = ff::DihedralForceField(
        {mol1, mol2, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );
    auto dihedral2 = ff::DihedralForceField(
        {mol1, mol1, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{1}
    );
    auto dihedral3 = ff::DihedralForceField(
        {mol1, mol2, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );

    _forceField->addDihedral(dihedral1);
    _forceField->addDihedral(dihedral2);
    _forceField->addDihedral(dihedral3);

    auto dihedralType1 = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 1.0,
            .phaseShift    = 1.0 * rad
        }
    );
    auto dihedralType2 = ff::DihedralType(
        DihedralId{1},
        DihedralParams{
            .forceConstant = 2.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 2.0 * rad
        }
    );

    _forceField->addDihedralType(dihedralType1);
    _forceField->addDihedralType(dihedralType2);

    auto setup = setup::ForceFieldSetup(*_settings, *_forceField);
    setup.setupDihedrals();

    const auto &dihedrals = _forceField->get_dihedrals();

    EXPECT_EQ(dihedrals[0].getType(), DihedralId{0});
    EXPECT_EQ(dihedrals[0].getParams().forceConstant, 1.0 * kcal_per_mol);
    EXPECT_EQ(dihedrals[0].getParams().phaseShift, 1.0 * rad);
    EXPECT_EQ(dihedrals[0].getParams().frequency, 1.0);

    EXPECT_EQ(dihedrals[1].getType(), DihedralId{1});
    EXPECT_EQ(dihedrals[1].getParams().forceConstant, 2.0 * kcal_per_mol);
    EXPECT_EQ(dihedrals[1].getParams().phaseShift, 2.0 * rad);
    EXPECT_EQ(dihedrals[1].getParams().frequency, 2.0);

    EXPECT_EQ(dihedrals[2].getType(), DihedralId{0});
    EXPECT_EQ(dihedrals[2].getParams().forceConstant, 1.0 * kcal_per_mol);
    EXPECT_EQ(dihedrals[2].getParams().phaseShift, 1.0 * rad);
    EXPECT_EQ(dihedrals[2].getParams().frequency, 1.0);

    EXPECT_EQ(_forceField->get_dihedralTypes().size(), 0);
}

/**
 * @brief test setupImproperDihedrals function
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupImproperDihedrals)
{
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};

    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    _simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});

    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});
    auto mol2 = _simulationBox.getMolView(MoleculeIndex{1});

    auto dihedral1 = ff::DihedralForceField(
        {mol1, mol2, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );
    auto dihedral2 = ff::DihedralForceField(
        {mol1, mol1, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{1}
    );
    auto dihedral3 = ff::DihedralForceField(
        {mol1, mol2, mol2, mol2},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );

    _forceField->addImproperDihedral(dihedral1);
    _forceField->addImproperDihedral(dihedral2);
    _forceField->addImproperDihedral(dihedral3);

    auto dihedralType1 = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 1.0 * kcal_per_mol,
            .frequency     = 1.0,
            .phaseShift    = 1.0 * rad
        }
    );
    auto dihedralType2 = ff::DihedralType(
        DihedralId{1},
        DihedralParams{
            .forceConstant = 2.0 * kcal_per_mol,
            .frequency     = 2.0,
            .phaseShift    = 2.0 * rad
        }
    );

    _forceField->addImproperDihedralType(dihedralType1);
    _forceField->addImproperDihedralType(dihedralType2);

    auto setup = setup::ForceFieldSetup(*_settings, *_forceField);
    setup.setupImproperDihedrals();

    const auto &improperDihedrals = _forceField->get_improperDihedrals();

    EXPECT_EQ(improperDihedrals[0].getType(), DihedralId{0});
    EXPECT_EQ(
        improperDihedrals[0].getParams().forceConstant,
        1.0 * kcal_per_mol
    );
    EXPECT_EQ(improperDihedrals[0].getParams().phaseShift, 1.0 * rad);
    EXPECT_EQ(improperDihedrals[0].getParams().frequency, 1.0);

    EXPECT_EQ(improperDihedrals[1].getType(), DihedralId{1});
    EXPECT_EQ(
        improperDihedrals[1].getParams().forceConstant,
        2.0 * kcal_per_mol
    );
    EXPECT_EQ(improperDihedrals[1].getParams().phaseShift, 2.0 * rad);
    EXPECT_EQ(improperDihedrals[1].getParams().frequency, 2.0);

    EXPECT_EQ(improperDihedrals[2].getType(), DihedralId{0});
    EXPECT_EQ(
        improperDihedrals[2].getParams().forceConstant,
        1.0 * kcal_per_mol
    );
    EXPECT_EQ(improperDihedrals[2].getParams().phaseShift, 1.0 * rad);
    EXPECT_EQ(improperDihedrals[2].getParams().frequency, 1.0);

    EXPECT_EQ(_forceField->get_improperDihedralTypes().size(), 0);
}

/**
 * @brief test setupForceField function
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupForceField)
{
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_MD);

    molsys::Molecule molecule1{MolType{0}};
    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});

    auto bond = ff::BondForceField(
        mol1,
        mol1,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{0}
    );
    auto angle = ff::AngleForceField(
        {mol1, mol1, mol1},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{0}
    );
    auto dihedral = ff::DihedralForceField(
        {mol1, mol1, mol1, mol1},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );
    auto improperDihedral = ff::DihedralForceField(
        {mol1, mol1, mol1, mol1},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );

    _forceField->addBond(bond);
    _forceField->addAngle(angle);
    _forceField->addDihedral(dihedral);
    _forceField->addImproperDihedral(improperDihedral);

    auto bondType = ff::BondType(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    auto angleType = ff::AngleType(
        AngleId{0},
        AngleParams{
            .equilibrium   = 2.0 * rad,
            .forceConstant = 3.0 * kcal_per_mol / rad / rad
        }
    );
    auto dihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 3.0 * kcal_per_mol,
            .frequency     = 4.0,
            .phaseShift    = 5.0 * rad
        }
    );
    auto improperDihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 4.0 * kcal_per_mol,
            .frequency     = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );

    _forceField->addBondType(bondType);
    _forceField->addAngleType(angleType);
    _forceField->addDihedralType(dihedralType);
    _forceField->addImproperDihedralType(improperDihedralType);

    setup::setupForceField(*_settings, *_forceField);

    const auto &bonds             = _forceField->get_bonds();
    const auto &angles            = _forceField->get_angles();
    const auto &dihedrals         = _forceField->get_dihedrals();
    const auto &improperDihedrals = _forceField->get_improperDihedrals();

    EXPECT_EQ(bonds[0].getType(), BondId{0});
    EXPECT_EQ(bonds[0].getParams().equilibrium, 1.0 * angstrom);
    EXPECT_EQ(
        bonds[0].getParams().forceConstant,
        2.0 * kcal_per_mol / angstrom / angstrom
    );

    EXPECT_EQ(angles[0].getType(), AngleId{0});
    EXPECT_EQ(angles[0].getParams().equilibrium, 2.0 * rad);
    EXPECT_EQ(
        angles[0].getParams().forceConstant,
        3.0 * kcal_per_mol / rad / rad
    );

    EXPECT_EQ(dihedrals[0].getType(), DihedralId{0});
    EXPECT_EQ(dihedrals[0].getParams().forceConstant, 3.0 * kcal_per_mol);
    EXPECT_EQ(dihedrals[0].getParams().frequency, 4.0);
    EXPECT_EQ(dihedrals[0].getParams().phaseShift, 5.0 * rad);

    EXPECT_EQ(improperDihedrals[0].getType(), DihedralId{0});
    EXPECT_EQ(
        improperDihedrals[0].getParams().forceConstant,
        4.0 * kcal_per_mol
    );
    EXPECT_EQ(improperDihedrals[0].getParams().frequency, 5.0);
    EXPECT_EQ(improperDihedrals[0].getParams().phaseShift, 6.0 * rad);
}

/**
 * @brief setupForceField should do nothing if force field is not activated
 *
 */
TEST_F(TestSetup, forceFieldSetupSetupForceFieldDoNothing)
{
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);

    molsys::Molecule molecule1{MolType{0}};
    _simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    auto mol1 = _simulationBox.getMolView(MoleculeIndex{0});

    auto bond = ff::BondForceField(
        mol1,
        mol1,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{0}
    );
    auto angle = ff::AngleForceField(
        {mol1, mol1, mol1},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{0}
    );
    auto dihedral = ff::DihedralForceField(
        {mol1, mol1, mol1, mol1},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );
    auto improperDihedral = ff::DihedralForceField(
        {mol1, mol1, mol1, mol1},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );

    _forceField->addBond(bond);
    _forceField->addAngle(angle);
    _forceField->addDihedral(dihedral);
    _forceField->addImproperDihedral(improperDihedral);

    auto bondType = ff::BondType(
        BondId{0},
        BondParams{
            .equilibrium   = 1.0 * angstrom,
            .forceConstant = 2.0 * kcal_per_mol / angstrom / angstrom
        }
    );
    auto angleType = ff::AngleType(
        AngleId{0},
        AngleParams{
            .equilibrium   = 2.0 * rad,
            .forceConstant = 3.0 * kcal_per_mol / rad / rad
        }
    );
    auto dihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 3.0 * kcal_per_mol,
            .frequency     = 4.0,
            .phaseShift    = 5.0 * rad
        }
    );
    auto improperDihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
            .forceConstant = 4.0 * kcal_per_mol,
            .frequency     = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );

    _forceField->addBondType(bondType);
    _forceField->addAngleType(angleType);
    _forceField->addDihedralType(dihedralType);
    _forceField->addImproperDihedralType(improperDihedralType);

    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    setup::setupForceField(*_settings, *_forceField);

    const auto &bonds             = _forceField->get_bonds();
    const auto &angles            = _forceField->get_angles();
    const auto &dihedrals         = _forceField->get_dihedrals();
    const auto &improperDihedrals = _forceField->get_improperDihedrals();

    EXPECT_NE(bonds[0].getParams().equilibrium, 1.0 * angstrom);
    EXPECT_NE(
        bonds[0].getParams().forceConstant,
        2.0 * kcal_per_mol / angstrom / angstrom
    );

    EXPECT_NE(angles[0].getParams().equilibrium, 2.0 * rad);
    EXPECT_NE(
        angles[0].getParams().forceConstant,
        3.0 * kcal_per_mol / rad / rad
    );

    EXPECT_NE(dihedrals[0].getParams().forceConstant, 3.0 * kcal_per_mol);
    EXPECT_NE(dihedrals[0].getParams().frequency, 4.0);
    EXPECT_NE(dihedrals[0].getParams().phaseShift, 5.0 * rad);

    EXPECT_NE(
        improperDihedrals[0].getParams().forceConstant,
        4.0 * kcal_per_mol
    );
    EXPECT_NE(improperDihedrals[0].getParams().frequency, 5.0);
    EXPECT_NE(improperDihedrals[0].getParams().phaseShift, 6.0 * rad);
}
