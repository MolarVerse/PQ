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
#include <vector>

#include "../potential/nonCoulomb/testForceFieldNonCoulomb.hpp"
#include "atom.hpp"
#include "coulombShiftedPotential.hpp"
#include "exceptions.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "intraNonBonded.hpp"
#include "intraNonBondedContainer.hpp"
#include "intraNonBondedMap.hpp"
#include "lennardJonesPair.hpp"
#include "matrix.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace pot
{
    class NonCoulombPair;   // forward declaration
}   // namespace pot

class TestIntraNonBonded : public TestNonCoulombPotentialFF
{
};

/**
 * @brief test findIntraNonBondedContainerByMolType method
 */
TEST_F(TestIntraNonBonded, findIntraNonBondedContainerByMolType)
{
    const auto intraNonBondedContainer1 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{0},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );
    const auto intraNonBondedContainer2 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{1},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );
    const auto intraNonBondedContainer3 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{2},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );

    auto intraNonBonded = intraNonBonded::IntraNonBonded();
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer1);
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer2);
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer3);

    const auto *intraNonBondedContainerPtr =
        intraNonBonded.findIntraNonBondedContainerByMolType(MolType{1});

    EXPECT_EQ(
        intraNonBondedContainerPtr->getMolType(),
        intraNonBondedContainer2.getMolType()
    );
    EXPECT_EQ(
        intraNonBondedContainerPtr->getPartners(),
        intraNonBondedContainer2.getPartners()
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            intraNonBonded.findIntraNonBondedContainerByMolType(MolType{3}),
        exc::IntraNonBondedException,
        "IntraNonBondedContainer with molType MolType(3) not found!"
    )
}

/**
 * @brief test fillIntraNonBondedMaps method
 */
TEST_F(TestIntraNonBonded, fillIntraNonBondedMaps)
{
    const auto intraNonBondedContainer1 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{0},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );
    const auto intraNonBondedContainer2 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{1},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );
    const auto intraNonBondedContainer3 =
        intraNonBonded::IntraNonBondedContainer(
            MolType{2},
            {{{.atomIndex = MolecularAtomIndex{1}, .isScaled14 = true}}}
        );

    auto intraNonBonded = intraNonBonded::IntraNonBonded();
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer1);
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer2);
    intraNonBonded.addIntraNonBondedContainer(intraNonBondedContainer3);

    auto simulationBox = molsys::SimulationBox();
    auto molecule1     = molsys::Molecule{MolType{0}};
    auto molecule2     = molsys::Molecule{MolType{1}};
    auto molecule3     = molsys::Molecule{MolType{2}};
    auto molecule4     = molsys::Molecule{MolType{1}};
    auto molecule5     = molsys::Molecule{MolType{2}};

    simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule3, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule4, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule5, .atoms = {}});

    intraNonBonded.fillIntraNonBondedMaps(simulationBox);

    EXPECT_EQ(intraNonBonded.getIntraNonBondedMaps().size(), 5);
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[0].get_molecule().get_molInfo(),
        simulationBox.getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[0].getPartners(),
        intraNonBondedContainer1.getPartners()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[1].get_molecule().get_molInfo(),
        simulationBox.getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[1].getPartners(),
        intraNonBondedContainer2.getPartners()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[2].get_molecule().get_molInfo(),
        simulationBox.getMolView(MoleculeIndex{2}).get_molInfo()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[2].getPartners(),
        intraNonBondedContainer3.getPartners()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[3].get_molecule().get_molInfo(),
        simulationBox.getMolView(MoleculeIndex{3}).get_molInfo()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[3].getPartners(),
        intraNonBondedContainer2.getPartners()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[4].get_molecule().get_molInfo(),
        simulationBox.getMolView(MoleculeIndex{4}).get_molInfo()
    );
    EXPECT_EQ(
        intraNonBonded.getIntraNonBondedMaps()[4].getPartners(),
        intraNonBondedContainer3.getPartners()
    );
}

/**
 * @brief test calculate method
 *
 * @details only wrapper for calculate method of IntraNonBondedMap class
 */
TEST_F(TestIntraNonBonded, calculate)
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

    auto intraNonBonded = intraNonBonded::IntraNonBonded();
    intraNonBonded.addIntraNonBondedMap(intraNonBondedMap);

    intraNonBonded.setCoulombPotential(
        std::make_shared<pot::CoulombShiftedPotential>(coulombPotential)
    );
    intraNonBonded.setNonCoulombPotential(
        std::make_shared<pot::ForceFieldNonCoulomb>(*_nonCoulombPotential)
    );
    EXPECT_NO_THROW(
        intraNonBonded.calculate(simulationBox, physicalData, potentialSettings)
    );
}
