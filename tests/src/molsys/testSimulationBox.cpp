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

#include "testSimulationBox.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "orthorhombicBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "triclinicBox.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "vectorNear.hpp"

/**
 * @brief tests numberOfAtoms function
 *
 */
TEST_F(TestSimulationBox, numberOfAtoms)
{
    EXPECT_EQ(_simulationBox->getNumberOfAtoms(), 5);
}

/**
 * @brief tests calculateDegreesOfFreedom function
 *
 */
TEST_F(TestSimulationBox, calculateDegreesOfFreedom)
{
    _simulationBox->calculateDegreesOfFreedom();
    EXPECT_EQ(_simulationBox->get_degreesOfFreedom(), 12);
}

/**
 * @brief tests calculateTotalForce function
 *
 */
TEST_F(TestSimulationBox, calculateTotalForce)
{
    auto totalForce = _simulationBox->calculateTotalForce();

    EXPECT_NEAR(
        totalForce.numerical_value_in(kcal_per_mol / angstrom),
        1.7320508075688772,
        1e-8
    );
}

/**
 * @brief tests calculateTotalForce function
 *
 */
TEST_F(TestSimulationBox, calculateTotalForceVector)
{
    auto totalForceVector = _simulationBox->calculateTotalForceVector();

    EXPECT_EQ(
        totalForceVector,
        linalg::Vec3D({1.0, 1.0, 1.0}) * (kcal_per_mol / angstrom)
    );
}

/**
 * @brief tests calculateCenterOfMass function
 *
 */
TEST_F(TestSimulationBox, centerOfMassOfMolecules)
{
    _simulationBox->calculateCenterOfMassMolecules();

    const auto molecule0 = _simulationBox->getMolView(MoleculeIndex{0});
    const auto molecule1 = _simulationBox->getMolView(MoleculeIndex{1});

    EXPECT_EQ(
        molecule0.get_molInfo()->get_centerOfMass(),
        linalg::Vec3D(1 / 3.0, 0.5, 0.0) * angstrom
    );
    EXPECT_EQ(
        molecule1.get_molInfo()->get_centerOfMass(),
        linalg::Vec3D(2 / 3.0, 0.0, 0.0) * angstrom
    );
}

/**
 * @brief tests findMoleculeType function
 *
 */
TEST_F(TestSimulationBox, findMolecule)
{
    auto molecule = _simulationBox->findMolecule(MolType{1});
    EXPECT_EQ(molecule.value().get_molInfo()->get_moltype(), MolType{1});

    molecule = _simulationBox->findMolecule(MolType{3});
    EXPECT_EQ(molecule, std::nullopt);
}

/**
 * @brief tests findMoleculeType function
 *
 */
TEST_F(TestSimulationBox, findMoleculeType)
{
    const auto molecule = _simulationBox->findMoleculeType(MolType{1});
    EXPECT_EQ(molecule.get_moltype(), MolType{1});

    EXPECT_THROW_MSG(
        [[maybe_unused]] auto &dummy =
            _simulationBox->findMoleculeType(MolType{3}),
        exc::RstFileException,
        "Molecule type MolType(3) not found"
    );
}

/**
 * @brief tests findMoleculeByAtomIndex function
 *
 */
TEST_F(TestSimulationBox, findMoleculeByAtomIndex)
{
    const auto &[molecule1, atomIndex1] =
        _simulationBox->findMoleculeByGlobalAtomIndex(GlobalAtomIndex{3});
    EXPECT_EQ(
        molecule1.get_molInfo(),
        _simulationBox->getMolView(MoleculeIndex{0}).get_molInfo()
    );
    EXPECT_EQ(atomIndex1, MolecularAtomIndex{2});

    const auto &[molecule2, atomIndex2] =
        _simulationBox->findMoleculeByGlobalAtomIndex(GlobalAtomIndex{4});
    EXPECT_EQ(
        molecule2.get_molInfo(),
        _simulationBox->getMolView(MoleculeIndex{1}).get_molInfo()
    );
    EXPECT_EQ(atomIndex2, MolecularAtomIndex{0});

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _simulationBox->findMoleculeByGlobalAtomIndex(GlobalAtomIndex{6}),
        exc::UserInputException,
        "Atom index GlobalAtomIndex(6) out of range - total number of atoms: 5"
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _simulationBox->findMoleculeByGlobalAtomIndex(GlobalAtomIndex{0}),
        exc::UserInputException,
        "Atom index GlobalAtomIndex(0) out of range - total number of atoms: 3"
    );
}

/**
 * @brief the lookup table gives the same molecule and atom as the walk
 *
 * @details molecules of 2, 0, 3 and 1 atoms (an empty molecule is the awkward
 * case: the walk takes the first molecule whose count reaches the index)
 */
TEST(TestSimulationBoxAtomIndexLookup, sameResultAsTheWalk)
{
    molsys::SimulationBox box;

    for (const size_t nAtoms : {2UL, 0UL, 3UL, 1UL})
    {
        molsys::Molecule molecule{MolType{0}};
        molecule.set_moltype(MolType{1});

        box.addMolecule(
            {.molecule = molecule, .atoms = std::vector<molsys::Atom>(nAtoms)}
        );
    }

    constexpr size_t totalAtoms = 6;

    std::vector<std::pair<molsys::MolView, MolecularAtomIndex>> walk;
    for (GlobalAtomIndex index{1}; index <= GlobalAtomIndex{totalAtoms};
         ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        walk.emplace_back(molecule, atom);
    }

    box.buildAtomIndexLookup();

    for (GlobalAtomIndex index{1}; index <= GlobalAtomIndex{totalAtoms};
         ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        EXPECT_EQ(
            molecule.get_molInfo(),
            walk[index.get() - 1].first.get_molInfo()
        ) << "atom "
          << index.toString();
        EXPECT_EQ(atom, walk[index.get() - 1].second)
            << "atom " << index.toString();
    }

    EXPECT_EQ(
        box.getMolView(MoleculeIndex{2}).get_molInfo(),
        walk[2].first.get_molInfo()
    );
    EXPECT_EQ(MolecularAtomIndex{0}, walk[2].second);
}

/**
 * @brief the table and the walk agree for every atom of a larger box
 *
 * @details 300 molecules with 0 to 5 atoms (sizes from a fixed pattern, so
 * empty molecules and runs of equal sizes are in there)
 */
TEST(TestSimulationBoxAtomIndexLookup, sameResultAsTheWalkForManyMolecules)
{
    molsys::SimulationBox box;

    size_t totalAtoms = 0;
    for (size_t molIndex = 0; molIndex < 300; ++molIndex)
    {
        const size_t nAtoms = ((molIndex * 7) + (molIndex / 3)) % 6;

        molsys::Molecule molecule{MolType{0}};
        molecule.set_moltype(MolType{1});

        box.addMolecule(
            {.molecule = molecule, .atoms = std::vector<molsys::Atom>(nAtoms)}
        );
        totalAtoms += nAtoms;
    }

    std::vector<std::pair<molsys::MolView, MolecularAtomIndex>> walk;
    for (GlobalAtomIndex index{1}; index <= GlobalAtomIndex{totalAtoms};
         ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        walk.emplace_back(molecule, atom);
    }

    box.buildAtomIndexLookup();

    size_t different = 0;
    for (GlobalAtomIndex index{1}; index <= GlobalAtomIndex{totalAtoms};
         ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        if (molecule.get_molInfo() !=
                walk[index.get() - 1].first.get_molInfo() ||
            atom != walk[index.get() - 1].second)
            ++different;
    }

    EXPECT_GT(totalAtoms, 600U);
    EXPECT_EQ(0U, different);
}

/**
 * @brief with the lookup table the errors are the same
 */
TEST(TestSimulationBoxAtomIndexLookup, sameErrors)
{
    molsys::SimulationBox box;

    for (const size_t nAtoms : {3UL, 2UL})
    {
        molsys::Molecule molecule{MolType{0}};
        molecule.set_moltype(MolType{1});

        box.addMolecule(
            {.molecule = molecule, .atoms = std::vector<molsys::Atom>(nAtoms)}
        );
    }

    box.buildAtomIndexLookup();

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            box.findMoleculeByGlobalAtomIndex(GlobalAtomIndex{6}),
        exc::UserInputException,
        "Atom index GlobalAtomIndex(6) out of range - total number of atoms: 5"
    );
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            box.findMoleculeByGlobalAtomIndex(GlobalAtomIndex{0}),
        exc::UserInputException,
        "Atom index GlobalAtomIndex(0) out of range - total number of atoms: 3"
    );
}

/**
 * @brief a table that does not fit the molecules is not used, and the table
 * is gone after clearAtomIndexLookup
 */
TEST(TestSimulationBoxAtomIndexLookup, staleOrClearedTableIsIgnored)
{
    molsys::SimulationBox box;

    const auto addMolecule = [&box](size_t nAtoms)
    {
        molsys::Molecule molecule{MolType{0}};
        molecule.set_moltype(MolType{1});

        box.addMolecule(
            {.molecule = molecule, .atoms = std::vector<molsys::Atom>(nAtoms)}
        );
    };

    addMolecule(2);
    box.buildAtomIndexLookup();
    addMolecule(2);   // the table was built for one molecule

    const auto [molecule, atom] =
        box.findMoleculeByGlobalAtomIndex(GlobalAtomIndex{4});
    EXPECT_EQ(
        box.getMolView(MoleculeIndex{1}).get_molInfo(),
        molecule.get_molInfo()
    );
    EXPECT_EQ(MolecularAtomIndex{1}, atom);

    box.buildAtomIndexLookup();
    box.clearAtomIndexLookup();

    const auto [molecule2, atom2] =
        box.findMoleculeByGlobalAtomIndex(GlobalAtomIndex{3});
    EXPECT_EQ(
        box.getMolView(MoleculeIndex{1}).get_molInfo(),
        molecule2.get_molInfo()
    );
    EXPECT_EQ(MolecularAtomIndex{0}, atom2);
}

/**
 * @brief tests findNecessaryMoleculeTypes function
 *
 */
TEST_F(TestSimulationBox, findNecessaryMoleculeTypes)
{
    auto             simulationBox = molsys::SimulationBox();
    molsys::Molecule molecule1{MolType{0}};
    molsys::Molecule molecule2{MolType{0}};
    molsys::Molecule molecule3{MolType{0}};

    molecule1.set_moltype(MolType{1});
    molecule2.set_moltype(MolType{2});
    molecule3.set_moltype(MolType{3});

    simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule3, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule2, .atoms = {}});
    simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});

    const auto moleculeType1 = molsys::MoleculeType(MolType{1});
    const auto moleculeType2 = molsys::MoleculeType(MolType{2});
    const auto moleculeType3 = molsys::MoleculeType(MolType{3});

    simulationBox.add_moleculeTypes(moleculeType1);
    simulationBox.add_moleculeTypes(moleculeType2);
    simulationBox.add_moleculeTypes(moleculeType3);

    auto necessaryMoleculeTypes = simulationBox.findNecessaryMoleculeTypes();
    EXPECT_EQ(necessaryMoleculeTypes.size(), 3);
    EXPECT_EQ(necessaryMoleculeTypes[0].get_moltype(), MolType{1});
    EXPECT_EQ(necessaryMoleculeTypes[1].get_moltype(), MolType{2});
    EXPECT_EQ(necessaryMoleculeTypes[2].get_moltype(), MolType{3});
}

/**
 * @brief tests checkCoulombRadiusCutoff function if the radius cut off is
 * larger than half of the minimal box
 */
TEST_F(TestSimulationBox, checkCoulombRadiusCutoff)
{
    const auto coulombRadiusCutoff = 1.0 * angstrom;

    molsys::OrthorhombicBox orthoBox1{
        {1.99 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox1, false);

    EXPECT_THROW_MSG(
        _simulationBox->checkCoulRadiusCutoff(
            ExceptionType::UserInputError,
            coulombRadiusCutoff
        ),
        exc::UserInputException,
        "Coulomb radius cut off is larger than half of the minimal box "
        "dimension"
    );

    EXPECT_THROW_MSG(
        _simulationBox->checkCoulRadiusCutoff(
            ExceptionType::ManostatError,
            coulombRadiusCutoff
        ),
        exc::ManostatException,
        "Coulomb radius cut off is larger than half of the minimal box "
        "dimension"
    );

    molsys::OrthorhombicBox orthoBox2{
        {10.0 * angstrom, 1.99 * angstrom, 10.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox2, false);

    EXPECT_THROW_MSG(
        _simulationBox->checkCoulRadiusCutoff(
            ExceptionType::UserInputError,
            coulombRadiusCutoff
        ),
        exc::UserInputException,
        "Coulomb radius cut off is larger than half of the minimal box "
        "dimension"
    );

    molsys::OrthorhombicBox orthoBox3{
        {10.0 * angstrom, 10.0 * angstrom, 1.99 * angstrom}
    };
    _simulationBox->setBox(orthoBox3, false);

    EXPECT_THROW_MSG(
        _simulationBox->checkCoulRadiusCutoff(
            ExceptionType::UserInputError,
            coulombRadiusCutoff
        ),
        exc::UserInputException,
        "Coulomb radius cut off is larger than half of the minimal box "
        "dimension"
    );
}

/**
 * @brief tests setup external to internal global vdw types map
 *
 */
TEST_F(TestSimulationBox, setupExternalToInternalGlobalVdwTypesMap)
{
    molsys::SimulationBox simulationBox;
    molsys::MoleculeType  molecule1(MolType{1});
    molsys::MoleculeType  molecule2(MolType{2});

    molecule1.add_externalGlobalVDWTypes(ExtVdwType{1});
    molecule1.add_externalGlobalVDWTypes(ExtVdwType{3});
    molecule1.add_externalGlobalVDWTypes(ExtVdwType{5});

    molecule2.add_externalGlobalVDWTypes(ExtVdwType{3});
    molecule2.add_externalGlobalVDWTypes(ExtVdwType{5});

    simulationBox.add_moleculeTypes(molecule1);
    simulationBox.add_moleculeTypes(molecule2);

    simulationBox.setupExternalToInternalGlobalVdwTypesMap();

    EXPECT_EQ(simulationBox.get_externalGlobalVdwTypes().size(), 3);
    EXPECT_EQ(
        simulationBox.get_externalGlobalVdwTypes(),
        std::vector<ExtVdwType>({ExtVdwType{1}, ExtVdwType{3}, ExtVdwType{5}})
    );

    const auto &externalToInternalMap =
        simulationBox.get_externalToInternalGlobalVDWTypes();

    EXPECT_EQ(externalToInternalMap.size(), 3);
    EXPECT_EQ(externalToInternalMap.at(ExtVdwType{1}), VdwType{0});
    EXPECT_EQ(externalToInternalMap.at(ExtVdwType{3}), VdwType{1});
    EXPECT_EQ(externalToInternalMap.at(ExtVdwType{5}), VdwType{2});
}

/**
 * @brief tests moleculeTypeExists function
 *
 */
TEST_F(TestSimulationBox, moleculeTypeExists)
{
    _simulationBox->get_moleculeTypes(MolTypeIndex{0}).set_moltype(MolType{1});
    _simulationBox->get_moleculeTypes(MolTypeIndex{1}).set_moltype(MolType{2});

    EXPECT_TRUE(_simulationBox->moleculeTypeExists(MolType{1}));
    EXPECT_FALSE(_simulationBox->moleculeTypeExists(MolType{3}));
}

/**
 * @brief tests findMoleculeTypeByString function
 *
 * @details findMoleculeTypeByString returns an optional size_t.
 *
 */
TEST_F(TestSimulationBox, findMoleculeTypeByString)
{
    _simulationBox->get_moleculeTypes(MolTypeIndex{0}).set_name("mol1");
    _simulationBox->get_moleculeTypes(MolTypeIndex{1}).set_name("mol2");

    EXPECT_EQ(
        _simulationBox->findMoleculeTypeByString("mol1").value(),
        MolType{1}
    );
    EXPECT_EQ(
        _simulationBox->findMoleculeTypeByString("mol2").value(),
        MolType{2}
    );
    EXPECT_EQ(
        _simulationBox->findMoleculeTypeByString("mol3").has_value(),
        false
    );
}

/**
 * @brief tests setPartialChargesOfMoleculesFromMoleculeTypes function
 *
 */
TEST_F(TestSimulationBox, setPartialChargesOfMoleculesFromMoleculeTypes)
{
    molsys::SimulationBox simulationBox;
    molsys::MoleculeType  molecule1(MolType{1});
    molsys::MoleculeType  molecule2(MolType{2});

    molecule1.set_partialCharges(
        {0.1 * elementary_charge,
         0.2 * elementary_charge,
         0.3 * elementary_charge}
    );
    molecule2.set_partialCharges(
        {0.4 * elementary_charge, 0.5 * elementary_charge}
    );

    molsys::Atom atom1;
    molsys::Atom atom2;
    molsys::Atom atom3;
    molsys::Atom atom4;
    molsys::Atom atom5;
    molsys::Atom atom6;
    molsys::Atom atom7;
    molsys::Atom atom8;

    molsys::Molecule molecule3(MolType{1});
    molsys::Molecule molecule4(MolType{2});
    molsys::Molecule molecule5(MolType{1});

    simulationBox.add_moleculeTypes(molecule1);
    simulationBox.add_moleculeTypes(molecule2);

    simulationBox.addMolecule(
        {.molecule = molecule3, .atoms = {atom1, atom2, atom3}}
    );
    simulationBox.addMolecule({.molecule = molecule4, .atoms = {atom4, atom5}});
    simulationBox.addMolecule(
        {.molecule = molecule5, .atoms = {atom6, atom7, atom8}}
    );

    simulationBox.setPartialChargesOfMoleculesFromMoleculeTypes();

    EXPECT_EQ(
        simulationBox.getMolView(MoleculeIndex{0}).getPartialCharges(),
        molecule1.get_partialCharges()
    );
    EXPECT_EQ(
        simulationBox.getMolView(MoleculeIndex{1}).getPartialCharges(),
        molecule2.get_partialCharges()
    );
    EXPECT_EQ(
        simulationBox.getMolView(MoleculeIndex{2}).getPartialCharges(),
        molecule1.get_partialCharges()
    );
}

/**
 * @brief tests setPartialChargesOfMoleculesFromMoleculeTypes function
 *
 */
TEST_F(
    TestSimulationBox,
    setPartialChargesOfMoleculesFromMoleculeTypesMoleculeTypeNotFound
)
{
    molsys::SimulationBox  simulationBox;
    const molsys::Molecule molecule1{MolType{1}};

    simulationBox.addMolecule({.molecule = molecule1, .atoms = {}});

    EXPECT_THROW_MSG(
        simulationBox.setPartialChargesOfMoleculesFromMoleculeTypes(),
        exc::UserInputException,
        "Molecule type MolType(1) not found in molecule types"
    );
}

/**
 * @brief tests molsys::removeNetForce()
 *
 */
TEST_F(TestSimulationBox, removeNetForce)
{
    molsys::SimulationBox simBox;
    auto                  atom1 = molsys::Atom();
    auto                  atom2 = molsys::Atom();
    auto                  atom3 = molsys::Atom();

    atom1.set_force(
        {3.0 * kcal_per_mol / angstrom,
         1.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    atom2.set_force(
        {2.0 * kcal_per_mol / angstrom,
         4.0 * kcal_per_mol / angstrom,
         -2.0 * kcal_per_mol / angstrom}
    );
    atom3.set_force(
        {1.0 * kcal_per_mol / angstrom,
         4.0 * kcal_per_mol / angstrom,
         2.0 * kcal_per_mol / angstrom}
    );

    simBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}},
         .atoms    = {atom1, atom2, atom3}}
    );

    EXPECT_VECTOR_NEAR(
        simBox.calculateTotalForceVector().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({6.0, 9.0, 0.0}),
        1e-10
    );

    simBox.removeNetForce();

    EXPECT_VECTOR_NEAR(
        simBox.calculateTotalForceVector().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({0.0, 0.0, 0.0}),
        1e-10
    );

    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{0})
            .get_force()
            .numerical_value_in(kcal_per_mol / angstrom),
        linalg::Vec3D({1.0, -2.0, 0.0}),
        1e-10
    );

    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{1})
            .get_force()
            .numerical_value_in(kcal_per_mol / angstrom),
        linalg::Vec3D({0.0, 1.0, -2.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{2})
            .get_force()
            .numerical_value_in(kcal_per_mol / angstrom),
        linalg::Vec3D({-1.0, 1.0, 2.0}),
        1e-10
    );
}

/**
 * @brief tests molsys::updateOldPositions()
 *
 */
TEST_F(TestSimulationBox, updateOldPositions)
{
    _simulationBox->get_atoms()[0].set_positionOld(
        linalg::Vec3D{9.0, 9.0, 9.0} * angstrom
    );
    _simulationBox->get_atoms()[1].set_positionOld(
        linalg::Vec3D{9.0, 9.0, 9.0} * angstrom
    );

    _simulationBox->updateOldPositions();

    for (const auto &atom : _simulationBox->get_atoms())
    {
        EXPECT_VECTOR_NEAR(
            atom.get_positionOld().numerical_value_in(angstrom),
            atom.get_position().numerical_value_in(angstrom),
            1e-10
        );
    }
}

TEST_F(TestSimulationBox, copyOwnsIndependentAtoms)
{
    molsys::SimulationBox copied = *_simulationBox;

    ASSERT_EQ(copied.getNumberOfAtoms(), _simulationBox->getNumberOfAtoms());
    ASSERT_EQ(
        copied.getNumberOfMolecules(),
        _simulationBox->getNumberOfMolecules()
    );
    EXPECT_NE(
        &copied.get_atoms(GlobalAtomIndex{0}),
        &_simulationBox->get_atoms(GlobalAtomIndex{0})
    );
    EXPECT_EQ(
        &copied.getMolView(MoleculeIndex{0}).get_atoms(MolecularAtomIndex{0}),
        &copied.get_atoms(GlobalAtomIndex{0})
    );
}

TEST_F(TestSimulationBox, validatesHybridIndexLists)
{
    _simulationBox->setupForcedOuterMolecules({0});
    EXPECT_TRUE(_simulationBox->getMolView(MoleculeIndex{0})
                    .get_molInfo()
                    ->get_isForcedOuter());
    EXPECT_THROW_MSG(
        _simulationBox->setupForcedCoreMolecules({0}),
        exc::UserInputException,
        "Ambiguous molecule index 0 - molecule cannot be in forced_core_list "
        "AND forced_layer_list/forced_outer_list at the same time"
    );

    _simulationBox->setupForcedCoreMolecules({1});
    EXPECT_TRUE(_simulationBox->getMolView(MoleculeIndex{1})
                    .get_molInfo()
                    ->get_isForcedCore());
    EXPECT_THROW_MSG(
        _simulationBox->setupForcedOuterMolecules({1}),
        exc::UserInputException,
        "Ambiguous molecule index 1 - molecule cannot be in forced_outer_list "
        "AND forced_core_list/forced_layer_list at the same time"
    );
    EXPECT_THROW_MSG(
        _simulationBox->setupForcedCoreMolecules({2}),
        exc::UserInputException,
        "Forced CORE region molecule index 2 out of range"
    );
    EXPECT_THROW_MSG(
        _simulationBox->setupForcedOuterMolecules({-1}),
        exc::UserInputException,
        "Forced outer region molecule index -1 out of range"
    );
}

TEST_F(TestSimulationBox, validatesForcedLayerList)
{
    molsys::SimulationBox simBox;
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});

    simBox.setupForcedCoreMolecules({0});
    simBox.setupForcedLayerMolecules({1});
    simBox.setupForcedOuterMolecules({2});

    EXPECT_TRUE(
        simBox.getMolView(MoleculeIndex{0}).get_molInfo()->get_isForcedCore()
    );
    EXPECT_TRUE(
        simBox.getMolView(MoleculeIndex{1}).get_molInfo()->get_isForcedLayer()
    );
    EXPECT_TRUE(
        simBox.getMolView(MoleculeIndex{2}).get_molInfo()->get_isForcedOuter()
    );

    EXPECT_THROW_MSG(
        simBox.setupForcedLayerMolecules({-1}),
        exc::UserInputException,
        "Forced Layer region molecule index -1 out of range"
    );
    EXPECT_THROW_MSG(
        simBox.setupForcedLayerMolecules({3}),
        exc::UserInputException,
        "Forced Layer region molecule index 3 out of range"
    );
    EXPECT_THROW_MSG(
        simBox.setupForcedLayerMolecules({0}),
        exc::UserInputException,
        "Ambiguous molecule index 0 - molecule cannot be in "
        "forced_layer_list AND forced_core_list/forced_outer_list at the same "
        "time"
    );
    EXPECT_THROW_MSG(
        simBox.setupForcedLayerMolecules({2}),
        exc::UserInputException,
        "Ambiguous molecule index 2 - molecule cannot be in "
        "forced_layer_list AND forced_core_list/forced_outer_list at the same "
        "time"
    );
    EXPECT_THROW_MSG(
        simBox.setupForcedCoreMolecules({1}),
        exc::UserInputException,
        "Ambiguous molecule index 1 - molecule cannot be in "
        "forced_core_list AND forced_layer_list/forced_outer_list at the same "
        "time"
    );
    EXPECT_THROW_MSG(
        simBox.setupForcedOuterMolecules({1}),
        exc::UserInputException,
        "Ambiguous molecule index 1 - molecule cannot be in "
        "forced_outer_list AND forced_core_list/forced_layer_list at the same "
        "time"
    );
}

TEST_F(TestSimulationBox, assignsInternalVdwTypesToAtoms)
{
    molsys::SimulationBox simBox;
    molsys::MoleculeType  type(MolType{1});
    type.add_externalGlobalVDWTypes(ExtVdwType{4});
    type.add_externalGlobalVDWTypes(ExtVdwType{9});
    simBox.add_moleculeTypes(type);

    molsys::Atom atom1;
    molsys::Atom atom2;
    atom1.set_externalGlobalVDWType(ExtVdwType{4});
    atom2.set_externalGlobalVDWType(ExtVdwType{9});

    molsys::Molecule molecule(MolType{1});
    simBox.addMolecule({.molecule = molecule, .atoms = {atom1, atom2}});

    simBox.setupExternalToInternalGlobalVdwTypesMap();

    auto moleculeResult = simBox.getMolView(MoleculeIndex{0});
    EXPECT_EQ(
        moleculeResult.get_atoms(MolecularAtomIndex{0})
            .get_internalGlobalVDWType(),
        VdwType{0}
    );
    EXPECT_EQ(
        moleculeResult.get_atoms(MolecularAtomIndex{1})
            .get_internalGlobalVDWType(),
        VdwType{1}
    );
}

TEST_F(TestSimulationBox, forceMetricsAndAtomStateUpdates)
{
    using linalg::Vec3D;

    size_t index = 1;
    for (auto &atom : _simulationBox->get_atoms())
    {
        const auto value = static_cast<double>(index++);
        atom.set_velocity(linalg::Vec3D{value, 0.0, 0.0} * angstrom / s);
        atom.set_force(
            {value * kcal_per_mol / angstrom,
             -value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom.set_forceInner(
            {value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom.set_forceOuter(
            {0.0 * kcal_per_mol / angstrom,
             value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom.set_qmCharge(value * elementary_charge);
    }

    _simulationBox->updateOldVelocities();
    _simulationBox->updateOldForces();

    EXPECT_GT(_simulationBox->calculateRMSForce(), Force::zero());
    EXPECT_GT(_simulationBox->calculateMaxForce(), Force::zero());
    EXPECT_GT(_simulationBox->calculateRMSForceOld(), Force::zero());
    EXPECT_GT(_simulationBox->calculateMaxForceOld(), Force::zero());

    _simulationBox->resetForcesInner();
    _simulationBox->resetForcesOuter();
    _simulationBox->resetQMCharges();
    for (const auto &atom : _simulationBox->get_atoms())
    {
        EXPECT_EQ(atom.get_forceInner(), Force3D::zero());
        EXPECT_EQ(atom.get_forceOuter(), Force3D::zero());
        EXPECT_FALSE(atom.get_qmCharge().has_value());
    }

    for (auto &atom : _simulationBox->get_atoms())
    {
        atom.set_forceInner(
            {1.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom.set_forceOuter(
            {0.0 * kcal_per_mol / angstrom,
             1.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
    }
    _simulationBox->resetAllForces();
    for (const auto &atom : _simulationBox->get_atoms())
    {
        EXPECT_EQ(atom.get_force(), Force3D::zero());
        EXPECT_EQ(atom.get_forceInner(), Force3D::zero());
        EXPECT_EQ(atom.get_forceOuter(), Force3D::zero());
    }

    const auto firstPosition =
        _simulationBox->get_atoms(GlobalAtomIndex{0}).get_position();
    GeneralSettings generalSettings;
    _simulationBox->initPositions(0.0, generalSettings);
    EXPECT_EQ(
        _simulationBox->get_atoms(GlobalAtomIndex{0}).get_position(),
        firstPosition
    );
}

TEST_F(TestSimulationBox, activeChargeAndEmptyForceRemoval)
{
    _simulationBox->getMolView(MoleculeIndex{0}).get_molInfo()->set_charge(2);
    _simulationBox->getMolView(MoleculeIndex{1}).get_molInfo()->set_charge(-1);
    _simulationBox->getMolView(MoleculeIndex{1}).deactivateMolecule();
    EXPECT_EQ(_simulationBox->calcActiveMolCharge(), 2);

    molsys::SimulationBox empty;
    EXPECT_NO_THROW(empty.removeNetForce());
}

TEST_F(TestSimulationBox, removeNetForceTouchesOnlyQMAtoms)
{
    molsys::SimulationBox simBox;
    molsys::Atom          qmAtom1;
    molsys::Atom          qmAtom2;
    molsys::Atom          mmAtom;

    qmAtom1.set_force(
        {3.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    qmAtom2.set_force(
        {1.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    mmAtom.set_isActive(false);

    simBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}},
         .atoms    = {qmAtom1, qmAtom2, mmAtom}}
    );

    simBox.removeNetForce();

    EXPECT_VECTOR_NEAR(
        simBox.get_atoms()[0].get_force().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({1.0, 0.0, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms()[1].get_force().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({-1.0, 0.0, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms()[2].get_force().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({0.0, 0.0, 0.0}),
        1e-10
    );
}

TEST_F(TestSimulationBox, unwrapActiveMoleculesGathersWholeMolecules)
{
    molsys::SimulationBox simBox;
    simBox.setBox(
        molsys::OrthorhombicBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        },
        false
    );

    auto addMolecule = [&simBox](const std::vector<double> &xPositions)
    {
        std::vector<molsys::Atom> atoms(xPositions.size());
        for (std::size_t index = 0; index < xPositions.size(); ++index)
            atoms[index].set_position(
                linalg::Vec3D{xPositions[index], 1.0, -2.0} * angstrom
            );

        simBox.addMolecule(
            {.molecule = molsys::Molecule{MolType{0}}, .atoms = atoms}
        );
    };

    // split molecule, a one-atom molecule across the edge, an MM molecule
    addMolecule({4.8, -4.6});
    addMolecule({-4.0});
    addMolecule({-4.9});
    simBox.getMolView(MoleculeIndex{2}).deactivateMolecule();

    simBox.unwrapActiveMolecules();

    const auto expected = std::vector<double>{4.8, 5.4, 6.0, -4.9};
    for (std::size_t index = 0; index < expected.size(); ++index)
    {
        EXPECT_VECTOR_NEAR(
            simBox.get_atoms(GlobalAtomIndex{index})
                .get_position()
                .numerical_value_in(angstrom),
            linalg::Vec3D({expected.at(index), 1.0, -2.0}),
            1e-12
        );
    }
}

TEST_F(TestSimulationBox, unwrapActiveMoleculesKeepsWholeMoleculesExactly)
{
    molsys::SimulationBox simBox;
    simBox.setBox(
        molsys::OrthorhombicBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        },
        false
    );

    const auto positions =
        std::vector<linalg::Vec3D>{{0.1, 0.2, 0.3}, {0.7, -1.1, 0.4}};

    std::vector<molsys::Atom> atoms(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index)
        atoms[index].set_position(positions[index] * angstrom);

    simBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = atoms}
    );

    simBox.unwrapActiveMolecules();

    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        EXPECT_EQ(
            simBox.get_atoms(GlobalAtomIndex{index}).get_position(),
            positions.at(index) * angstrom
        );
    }
}

TEST_F(TestSimulationBox, unwrapActiveMoleculesUsesTheNearestImageInSkewCells)
{
    molsys::SimulationBox simBox;
    simBox.setBox(
        molsys::TriclinicBox{
            linalg::Vec3D{10.0, 20.0, 10.0} * angstrom,
            {90.0 * deg, 90.0 * deg, 60.0 * deg},
            false
        },
        false
    );

    // both displacements are their own nearest image (4.47 Å), but rounding
    // the fractional coordinates shifts them by the a axis (6.32 Å)
    const auto positions = std::vector<linalg::Vec3D>{
        {1.0, 1.0, 1.0},
        {5.0, -1.0, 1.0},
        {-3.0, 3.0, 1.0}
    };

    std::vector<molsys::Atom> atoms(2);
    atoms[0].set_position(positions[0] * angstrom);
    atoms[1].set_position(positions[1] * angstrom);
    simBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = atoms}
    );

    std::vector<molsys::Atom> other(1);
    other[0].set_position(positions[2] * angstrom);
    simBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = other}
    );

    simBox.unwrapActiveMolecules();

    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        EXPECT_EQ(
            simBox.get_atoms(GlobalAtomIndex{index}).get_position(),
            positions.at(index) * angstrom
        ) << index;
    }
}
