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

#include "../potential/nonCoulomb/testForceFieldNonCoulomb.hpp"
#include "angleForceField.hpp"
#include "angleType.hpp"
#include "atom.hpp"
#include "bondForceField.hpp"
#include "bondType.hpp"
#include "coulombShiftedPotential.hpp"
#include "dihedralForceField.hpp"
#include "dihedralType.hpp"
#include "exceptions.hpp"
#include "forceField.hpp"
#include "forceFieldClass.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "hybridSettings.hpp"
#include "jCouplingType.hpp"
#include "lennardJonesPair.hpp"
#include "matrix.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"
#include "vector3d/vector3dClass.hpp"

namespace pot
{
    class NonCoulombPair;   // forward declaration
}   // namespace pot

class TestForceField : public TestNonCoulombPotentialFF
{
};

/**
 * @brief tests findBondTypeById function
 *
 */
TEST_F(TestForceField, findBondTypeById)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);
    const auto           bondType   = ff::BondType(
        BondId{0},
        BondParams{
                        .equilibrium   = 1.0 * angstrom,
                        .forceConstant = 1.0 * kcal_per_mol / angstrom / angstrom
        }
    );

    forceField.addBondType(bondType);

    EXPECT_EQ(forceField.findBondTypeById(BondId{0}), bondType);
}

/**
 * @brief tests findBondTypeById function for not found error
 *
 */
TEST_F(TestForceField, findBondTypeByIdNotFoundError)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    EXPECT_THROW_MSG(
        const auto _ = forceField.findBondTypeById(BondId{0}),
        exc::TopologyException,
        "Bond type with id " + BondId(0).toString() + " not found."
    );
}

/**
 * @brief tests findAngleTypeById function
 *
 */
TEST_F(TestForceField, findAngleTypeById)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);
    auto                 angleType  = ff::AngleType(
        AngleId{0},
        AngleParams{
                             .equilibrium   = 1.0 * rad,
                             .forceConstant = 1.0 * kcal_per_mol / rad / rad
        }
    );

    forceField.addAngleType(angleType);

    EXPECT_EQ(forceField.findAngleTypeById(AngleId{0}), angleType);
}

/**
 * @brief tests findAngleTypeById function for not found error
 *
 */
TEST_F(TestForceField, findAngleTypeByIdNotFoundError)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    EXPECT_THROW_MSG(
        const auto _ = forceField.findAngleTypeById(AngleId{0}),
        exc::TopologyException,
        "Angle type with id " + AngleId(0).toString() + " not found."
    );
}

/**
 * @brief tests findDihedralTypeById function
 *
 */
TEST_F(TestForceField, findDihedralTypeById)
{
    const HybridSettings hybridSettings;
    auto                 forceField   = ff::ForceField(hybridSettings);
    auto                 dihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
                            .forceConstant = 1.0 * kcal_per_mol,
                            .frequency     = 1.0,
                            .phaseShift    = 1.0 * rad
        }
    );

    forceField.addDihedralType(dihedralType);

    EXPECT_EQ(forceField.findDihedralTypeById(DihedralId{0}), dihedralType);
}

/**
 * @brief tests findDihedralTypeById function for not found error
 *
 */
TEST_F(TestForceField, findDihedralTypeByIdNotFoundError)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    EXPECT_THROW_MSG(
        const auto _ = forceField.findDihedralTypeById(DihedralId{0}),
        exc::TopologyException,
        "Dihedral type with id " + DihedralId(0).toString() + " not found."
    );
}

/**
 * @brief tests findImproperTypeById function
 *
 */
TEST_F(TestForceField, findImproperTypeById)
{
    const HybridSettings hybridSettings;
    auto                 forceField           = ff::ForceField(hybridSettings);
    auto                 improperDihedralType = ff::DihedralType(
        DihedralId{0},
        DihedralParams{
                            .forceConstant = 1.0 * kcal_per_mol,
                            .frequency     = 1.0,
                            .phaseShift    = 1.0 * rad
        }
    );

    forceField.addImproperDihedralType(improperDihedralType);

    EXPECT_EQ(
        forceField.findImproperTypeById(DihedralId{0}),
        improperDihedralType
    );
}

/**
 * @brief tests findImproperTypeById function for not found error
 *
 */
TEST_F(TestForceField, findImproperDihedralTypeByIdNotFoundError)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    EXPECT_THROW_MSG(
        const auto _ = forceField.findImproperTypeById(DihedralId{0}),
        exc::TopologyException,
        "Improper dihedral type with id " + DihedralId(0).toString() +
            " not found."
    );
}

/**
 * @brief tests findJCouplingTypeById function
 *
 */
TEST_F(TestForceField, findJCouplingTypeById)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);
    const auto           params     = JCouplingParams{
                      .J0            = 1.0,
                      .forceConstant = 2.0,
                      .a             = 3.0,
                      .b             = 4.0,
                      .c             = 5.0,
                      .phaseShift    = 0.5 * rad
    };

    forceField.addJCouplingType(ff::JCouplingType(0, params));
    forceField.addJCouplingType(ff::JCouplingType(1, params));

    EXPECT_EQ(
        forceField.findJCouplingTypeById(1),
        ff::JCouplingType(1, params)
    );
}

/**
 * @brief tests findJCouplingTypeById function for not found error
 *
 */
TEST_F(TestForceField, findJCouplingTypeByIdNotFoundError)
{
    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    EXPECT_THROW_MSG(
        const auto _ = forceField.findJCouplingTypeById(0),
        exc::TopologyException,
        "J-coupling type with id 0 not found."
    );
}

/**
 * @brief tests calculateBondedInteractions
 *
 * @details checks only if all energies are not zero - rest is checked in the
 * respective test files
 *
 */
TEST_F(TestForceField, calculateBondedInteractions)
{
    auto box = molsys::SimulationBox();

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    box.setBox(orthoBox, false);

    PotentialSettings potentialSettings;
    potentialSettings.setCoulombRadiusCutoffByUser(20.0 * angstrom);
    auto physicalData     = physicalData::PhysicalData();
    auto coulombPotential = pot::CoulombShiftedPotential(potentialSettings);

    auto nonCoulombPair = pot::LennardJonesPair(
        ExtVdwType(0),
        ExtVdwType(1),
        15.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 4.0 * kcal_per_mol * angstrom12
        }
    );
    _setNonCoulombPairsMatrix(
        linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>(2, 2)
    );
    _setNonCoulombPairsMatrix(0, 1, nonCoulombPair);

    auto molecule = molsys::Molecule();

    molecule.set_moltype(MolType{0});

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();
    auto atom4 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom2->set_position(linalg::Vec3D{1.0, 1.0, 1.0} * angstrom);
    atom3->set_position(linalg::Vec3D{1.0, 2.0, 3.0} * angstrom);
    atom4->set_position(linalg::Vec3D{4.0, 2.0, 3.0} * angstrom);

    atom1->set_force(Force3D::zero());
    atom2->set_force(Force3D::zero());
    atom3->set_force(Force3D::zero());
    atom4->set_force(Force3D::zero());

    atom1->set_internalGlobalVDWType(VdwType{0});
    atom2->set_internalGlobalVDWType(VdwType{1});
    atom3->set_internalGlobalVDWType(VdwType{0});
    atom4->set_internalGlobalVDWType(VdwType{1});

    atom1->set_atomType(AtomType{0});
    atom2->set_atomType(AtomType{1});
    atom3->set_atomType(AtomType{0});
    atom4->set_atomType(AtomType{1});

    atom1->set_partialCharge(1.0 * elementary_charge);
    atom2->set_partialCharge(-0.5 * elementary_charge);
    atom3->set_partialCharge(1.0 * elementary_charge);
    atom4->set_partialCharge(-0.5 * elementary_charge);

    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);
    molecule.add_atoms(atom3);
    molecule.add_atoms(atom4);

    auto bondForceField = ff::BondForceField(
        &molecule,
        &molecule,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        BondId{0}
    );
    auto angleForceField = ff::AngleForceField(
        {&molecule, &molecule, &molecule},
        {MolecularAtomIndex{0}, MolecularAtomIndex{1}, MolecularAtomIndex{2}},
        AngleId{0}
    );
    auto dihedralForceField = ff::DihedralForceField(
        {&molecule, &molecule, &molecule, &molecule},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );
    auto improperDihedralForceField = ff::DihedralForceField(
        {&molecule, &molecule, &molecule, &molecule},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        DihedralId{0}
    );

    bondForceField.setParams(
        BondParams{
            .equilibrium   = 1.2 * angstrom,
            .forceConstant = 3.0 * kcal_per_mol / angstrom / angstrom
        }
    );

    angleForceField.setParams(
        AngleParams{
            .equilibrium   = 90 * M_PI / 180.0 * rad,
            .forceConstant = 3.0 * kcal_per_mol / rad / rad
        }
    );

    dihedralForceField.setParams({DihedralParams{
        .forceConstant = 3.0 * kcal_per_mol / rad / rad,
        .frequency     = 3,
        .phaseShift    = 180.0 * M_PI / 180.0 * rad
    }});

    dihedralForceField.setIsLinker(true);

    improperDihedralForceField.setParams({DihedralParams{
        .forceConstant = 3.0 * kcal_per_mol / rad / rad,
        .frequency     = 3,
        .phaseShift    = 180.0 * M_PI / 180.0 * rad
    }});
    improperDihedralForceField.setIsLinker(false);

    potentialSettings.set_scale14CoulombByUser(0.75);
    potentialSettings.set_scale14VDWByUser(0.5);

    const HybridSettings hybridSettings;
    auto                 forceField = ff::ForceField(hybridSettings);

    forceField.addBond(bondForceField);
    forceField.addAngle(angleForceField);
    forceField.addDihedral(dihedralForceField);
    forceField.addImproperDihedral(improperDihedralForceField);
    forceField.setCoulombPotential(
        std::make_shared<pot::CoulombShiftedPotential>(coulombPotential)
    );
    forceField.setNonCoulombPotential(
        std::make_shared<pot::ForceFieldNonCoulomb>(*_nonCoulombPotential)
    );

    forceField
        .calculateBondedInteractions(box, physicalData, potentialSettings);

    EXPECT_NE(physicalData.get_bondEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_angleEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_dihedralEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_improperEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_coulombEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_nonCoulombEnergy(), EnergyPerMol::zero());
    EXPECT_NE(physicalData.get_virial(), VirialPerMol::zero());
}

/**
 * @brief test correctLinker
 *
 */
TEST_F(TestForceField, correctLinker)
{
    PotentialSettings potentialSettings;
    potentialSettings.setCoulombRadiusCutoffByUser(10.0 * angstrom);
    auto coulombPotential = pot::CoulombShiftedPotential(potentialSettings);

    auto nonCoulombPair = pot::LennardJonesPair(
        ExtVdwType(0),
        ExtVdwType(1),
        5.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 4.0 * kcal_per_mol * angstrom12
        }
    );
    _setNonCoulombPairsMatrix(
        linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>(2, 2)
    );
    _setNonCoulombPairsMatrix(0, 1, nonCoulombPair);

    auto molecule = molsys::Molecule();

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_force(Force3D::zero());
    atom2->set_force(Force3D::zero());
    atom1->set_internalGlobalVDWType(VdwType{0});
    atom2->set_internalGlobalVDWType(VdwType{1});
    atom1->set_atomType(AtomType{0});
    atom2->set_atomType(AtomType{1});
    atom1->set_partialCharge(1.0 * elementary_charge);
    atom2->set_partialCharge(-0.5 * elementary_charge);

    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);

    physicalData::PhysicalData physicalData;

    const auto force = ff::correctLinker<ff::BondForceField>(
        coulombPotential,
        *_nonCoulombPotential,
        physicalData,
        &molecule,
        &molecule,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        1.0 * angstrom,
        potentialSettings.get_scale14Coulomb(),
        potentialSettings.get_scale14VDW()
    );

    EXPECT_NEAR(
        force.numerical_value_in(kcal_per_mol / angstrom),
        104.37153798653807,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        -6,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        134.48580380716751,
        1e-6
    );

    physicalData.reset();

    potentialSettings.set_scale14CoulombByUser(0.75);
    potentialSettings.set_scale14VDWByUser(0.5);

    const auto forceScaled = ff::correctLinker<ff::DihedralForceField>(
        coulombPotential,
        *_nonCoulombPotential,
        physicalData,
        &molecule,
        &molecule,
        MolecularAtomIndex{0},
        MolecularAtomIndex{1},
        1.0 * angstrom,
        potentialSettings.get_scale14Coulomb(),
        potentialSettings.get_scale14VDW()
    );

    EXPECT_NEAR(
        forceScaled.numerical_value_in(kcal_per_mol / angstrom),
        11.092884496634518,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        -3,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        33.621450951791878,
        1e-6
    );
}
