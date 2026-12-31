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

#include <cmath>
#include <memory>
#include <vector>

#include "../potential/nonCoulomb/testForceFieldNonCoulomb.hpp"
#include "atom.hpp"
#include "coulombShiftedPotential.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "intraNonBondedContainer.hpp"
#include "intraNonBondedMap.hpp"
#include "lennardJonesPair.hpp"
#include "matrix.hpp"
#include "matrixNear.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace pot
{
    class NonCoulombPair;   // forward declaration
}   // namespace pot

class TestIntraNonBondedMap : public TestNonCoulombPotentialFF
{
   protected:
    physicalData::PhysicalData _calculatePair(
        molsys::SimulationBox                   &simulationBox,
        molsys::Molecule                        &molecule,
        intraNonBonded::IntraNonBondedContainer &container,
        const Pos3D                             &position2
    );
};

physicalData::PhysicalData TestIntraNonBondedMap::_calculatePair(
    molsys::SimulationBox                   &simulationBox,
    molsys::Molecule                        &molecule,
    intraNonBonded::IntraNonBondedContainer &container,
    const Pos3D                             &position2
)
{
    molsys::Atom atom1;
    molsys::Atom atom2;

    atom1.set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom2.set_position(position2);
    atom1.set_force(Force3D::zero());
    atom2.set_force(Force3D::zero());
    atom1.set_internalGlobalVDWType(VdwType{0});
    atom2.set_internalGlobalVDWType(VdwType{1});
    atom1.set_atomType(AtomType{0});
    atom2.set_atomType(AtomType{1});
    atom1.set_partialCharge(0.5 * elementary_charge);
    atom2.set_partialCharge(-0.5 * elementary_charge);

    PotentialSettings potentialSettings;
    potentialSettings.set_scale14CoulombByUser(0.75);
    potentialSettings.set_scale14VDWByUser(0.75);
    potentialSettings.setCoulombRadiusCutoffByUser(10.0 * angstrom);

    auto coulombPotential = pot::CoulombShiftedPotential(potentialSettings);
    _setNonCoulombPairsMatrix(
        linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>(2, 2)
    );

    auto nonCoulombPair = pot::LennardJonesPair(
        ExtVdwType(0),
        ExtVdwType(1),
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    _setNonCoulombPairsMatrix(0, 1, nonCoulombPair);
    _setNonCoulombPairsMatrix(1, 0, nonCoulombPair);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simulationBox.setBox(orthoBox, false);

    auto physicalData = physicalData::PhysicalData();

    simulationBox.addMolecule({.molecule = molecule, .atoms = {atom1, atom2}});

    auto intraNonBondedMap = intraNonBonded::IntraNonBondedMap(
        simulationBox.getMolView(MoleculeIndex{0}),
        &container
    );

    intraNonBondedMap.calculate(
        &coulombPotential,
        _nonCoulombPotential.get(),
        simulationBox,
        physicalData,
        potentialSettings
    );

    return physicalData;
}

/**
 * @brief Test fixture class for the IntraNonBondedMap class
 */
TEST_F(TestIntraNonBondedMap, calculateSingleInteractionAndCalculate)
{
    auto molecule = molsys::Molecule{MolType{0}};

    molsys::Atom atom1;
    molsys::Atom atom2;

    atom1.set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom2.set_position(linalg::Vec3D{0.0, 0.0, 11.0} * angstrom);
    atom1.set_force(Force3D::zero());
    atom2.set_force(Force3D::zero());
    atom1.set_internalGlobalVDWType(VdwType{0});
    atom2.set_internalGlobalVDWType(VdwType{1});
    atom1.set_atomType(AtomType{0});
    atom2.set_atomType(AtomType{1});
    atom1.set_partialCharge(0.5 * elementary_charge);
    atom2.set_partialCharge(-0.5 * elementary_charge);

    PotentialSettings potentialSettings;
    potentialSettings.set_scale14CoulombByUser(0.75);
    potentialSettings.set_scale14VDWByUser(0.75);

    auto intraNonBondedType = intraNonBonded::IntraNonBondedContainer(
        MolType{0},
        {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
    );
    molsys::SimulationBox molBox;
    molBox.addMolecule({.molecule = molecule, .atoms = {atom1, atom2}});
    auto molView = molBox.getMolView(MoleculeIndex{0});

    auto intraNonBondedMap =
        intraNonBonded::IntraNonBondedMap(molView, &intraNonBondedType);

    potentialSettings.setCoulombRadiusCutoffByUser(10.0 * angstrom);

    auto coulombPotential = pot::CoulombShiftedPotential(potentialSettings);
    _setNonCoulombPairsMatrix(
        linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>(2, 2)
    );

    auto nonCoulombPair = pot::LennardJonesPair(
        ExtVdwType(0),
        ExtVdwType(1),
        10.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    _setNonCoulombPairsMatrix(0, 1, nonCoulombPair);
    _setNonCoulombPairsMatrix(1, 0, nonCoulombPair);

    auto simulationBox = molsys::SimulationBox();

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simulationBox.setBox(orthoBox, false);

    auto physicalData = physicalData::PhysicalData();

    const auto shiftVirial = linalg::tensor3D{
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 341.85768993269039 * 0.75}
    };

    const auto [coulombEnergy, nonCoulombEnergy] =
        intraNonBondedMap.calculateSingleInteraction(
            MolecularAtomIndex{0},
            intraNonBondedType.getPartners()[0][0],
            simulationBox.getBoxDimensions(),
            &coulombPotential,
            _nonCoulombPotential.get(),
            potentialSettings
        );

    EXPECT_NEAR(
        coulombEnergy.numerical_value_in(kcal_per_mol),
        -67.242901903583757 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        nonCoulombEnergy.numerical_value_in(kcal_per_mol),
        5.0 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[0].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[1].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[2].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        34.185768993269036 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[0].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[1].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[2].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        -34.185768993269036 * 0.75,
        1e-6
    );
    EXPECT_MATRIX_NEAR(
        molView.getAtomShiftVirial(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol),
        shiftVirial,
        1e-6
    );
    EXPECT_MATRIX_NEAR(
        molView.getAtomShiftVirial(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol),
        linalg::tensor3D{0.0},
        1e-6
    );

    molView.setAtomForcesToZero();
    molView.get_atoms(MolecularAtomIndex{0})
        .set_shiftVirial(VirialPerMol::zero());
    molView.get_atoms(MolecularAtomIndex{1})
        .set_shiftVirial(VirialPerMol::zero());
    physicalData.reset();

    intraNonBondedMap.calculate(
        &coulombPotential,
        _nonCoulombPotential.get(),
        simulationBox,
        physicalData,
        potentialSettings
    );

    EXPECT_NEAR(
        physicalData.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        -67.242901903583757 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_intraCoulombEnergy().numerical_value_in(kcal_per_mol),
        -67.242901903583757 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        5.0 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_intraNonCoulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        5.0 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[0].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[1].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{0})[2].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        34.185768993269036 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[0].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[1].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        0.0,
        1e-6
    );
    EXPECT_NEAR(
        molView.getAtomForce(MolecularAtomIndex{1})[2].numerical_value_in(
            kcal_per_mol / angstrom
        ),
        -34.185768993269036 * 0.75,
        1e-6
    );
    EXPECT_MATRIX_NEAR(
        molView.getAtomShiftVirial(MolecularAtomIndex{0})
            .numerical_value_in(kcal_per_mol),
        shiftVirial,
        1e-6
    );
    EXPECT_MATRIX_NEAR(
        molView.getAtomShiftVirial(MolecularAtomIndex{1})
            .numerical_value_in(kcal_per_mol),
        linalg::tensor3D{0.0},
        1e-6
    );
}

TEST_F(TestIntraNonBondedMap, scaledPartnerAtomOne)
{
    auto molecule  = molsys::Molecule{MolType{0}};
    auto container = intraNonBonded::IntraNonBondedContainer(
        MolType{0},
        {{}, {{.atomIndex = MolecularAtomIndex{0}, .isScaled14 = true}}}
    );

    molsys::SimulationBox molBox;

    const auto physicalData = _calculatePair(
        molBox,
        molecule,
        container,
        linalg::Vec3D{0.0, 0.0, 11.0} * angstrom
    );

    EXPECT_NEAR(
        physicalData.get_intraCoulombEnergy().numerical_value_in(kcal_per_mol),
        -67.242901903583757 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_intraNonCoulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        5.0 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molBox.getMolView(MoleculeIndex{0})
            .getAtomForce(MolecularAtomIndex{0})[2]
            .numerical_value_in(kcal_per_mol / angstrom),
        34.185768993269036 * 0.75,
        1e-6
    );
    EXPECT_NEAR(
        molBox.getMolView(MoleculeIndex{0})
            .getAtomForce(MolecularAtomIndex{1})[2]
            .numerical_value_in(kcal_per_mol / angstrom),
        -34.185768993269036 * 0.75,
        1e-6
    );
}

TEST_F(TestIntraNonBondedMap, unscaledPartner)
{
    auto molecule  = molsys::Molecule{MolType{0}};
    auto container = intraNonBonded::IntraNonBondedContainer(
        MolType{0},
        {{}, {{.atomIndex = MolecularAtomIndex{0}, .isScaled14 = false}}}
    );

    molsys::SimulationBox molBox;

    const auto physicalData = _calculatePair(
        molBox,
        molecule,
        container,
        linalg::Vec3D{0.0, 0.0, 11.0} * angstrom
    );

    EXPECT_NEAR(
        physicalData.get_intraCoulombEnergy().numerical_value_in(kcal_per_mol),
        -67.242901903583757,
        1e-6
    );
    EXPECT_NEAR(
        physicalData.get_intraNonCoulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        5.0,
        1e-6
    );
    EXPECT_NEAR(
        molBox.getMolView(MoleculeIndex{0})
            .getAtomForce(MolecularAtomIndex{0})[2]
            .numerical_value_in(kcal_per_mol / angstrom),
        34.185768993269036,
        1e-6
    );
    EXPECT_NEAR(
        molBox.getMolView(MoleculeIndex{0})
            .getAtomForce(MolecularAtomIndex{1})[2]
            .numerical_value_in(kcal_per_mol / angstrom),
        -34.185768993269036,
        1e-6
    );
}

TEST_F(TestIntraNonBondedMap, shiftVirialIsShiftTimesForce)
{
    auto molecule  = molsys::Molecule{MolType{0}};
    auto container = intraNonBonded::IntraNonBondedContainer(
        MolType{0},
        {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = false}}}
    );

    molsys::SimulationBox molBox;
    _calculatePair(
        molBox,
        molecule,
        container,
        linalg::Vec3D{1.0, 0.5, 11.0} * angstrom
    );

    const auto  molView = molBox.getMolView(MoleculeIndex{0});
    const auto &force   = molView.getAtomForce(MolecularAtomIndex{0});
    const Pos3D shift{0.0 * angstrom, 0.0 * angstrom, 10.0 * angstrom};

    const auto shiftVirial = molView.getAtomShiftVirial(MolecularAtomIndex{0})
                                 .numerical_value_in(kcal_per_mol);
    const auto expected =
        VirialPerMol{tensorProduct(shift, force)}.numerical_value_in(
            kcal_per_mol
        );

    // the force has x and y components: the z row is not only diagonal
    EXPECT_GT(std::abs(expected[2][0]), 1.0);
    EXPECT_GT(std::abs(expected[2][1]), 1.0);
    EXPECT_MATRIX_NEAR(shiftVirial, expected, 1e-10);
}
