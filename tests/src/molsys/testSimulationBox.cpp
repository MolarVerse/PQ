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
    EXPECT_EQ(_simulationBox->getDegreesOfFreedom(), 12);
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

    auto molecules = _simulationBox->getMolecules();

    EXPECT_EQ(
        molecules[0].getCenterOfMass(),
        linalg::Vec3D(1 / 3.0, 0.5, 0.0) * angstrom
    );
    EXPECT_EQ(
        molecules[1].getCenterOfMass(),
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
    EXPECT_EQ(molecule.value().getMoltype(), MolType{1});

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
    EXPECT_EQ(molecule.getMoltype(), MolType{1});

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
        _simulationBox->findMoleculeByGlobalAtomIndex(3);
    EXPECT_EQ(molecule1, _simulationBox->getMolecules().data());
    EXPECT_EQ(atomIndex1, AtomIndex{2});

    const auto &[molecule2, atomIndex2] =
        _simulationBox->findMoleculeByGlobalAtomIndex(4);
    EXPECT_EQ(molecule2, &(_simulationBox->getMolecules()[1]));
    EXPECT_EQ(atomIndex2, AtomIndex{0});

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _simulationBox->findMoleculeByGlobalAtomIndex(6),
        exc::UserInputException,
        "Atom index 6 out of range - total number of atoms: 5"
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _simulationBox->findMoleculeByGlobalAtomIndex(0),
        exc::UserInputException,
        "Atom index 0 out of range - total number of atoms: 3"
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
        molsys::Molecule molecule;
        molecule.setMoltype(MolType{1});

        for (size_t i = 0; i < nAtoms; ++i)
            molecule.addAtom(std::make_shared<molsys::Atom>());

        box.addMolecule(molecule);
    }

    constexpr size_t totalAtoms = 6;

    std::vector<std::pair<const molsys::Molecule *, AtomIndex>> walk;
    for (size_t index = 1; index <= totalAtoms; ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        walk.emplace_back(molecule, atom);
    }

    box.buildAtomIndexLookup();

    for (size_t index = 1; index <= totalAtoms; ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        EXPECT_EQ(molecule, walk[index - 1].first) << "atom " << index;
        EXPECT_EQ(atom, walk[index - 1].second) << "atom " << index;
    }

    EXPECT_EQ(&box.getMolecules()[2], walk[2].first);
    EXPECT_EQ(AtomIndex{0}, walk[2].second);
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

        molsys::Molecule molecule;
        molecule.setMoltype(MolType{1});

        for (size_t i = 0; i < nAtoms; ++i)
            molecule.addAtom(std::make_shared<molsys::Atom>());

        box.addMolecule(molecule);
        totalAtoms += nAtoms;
    }

    std::vector<std::pair<const molsys::Molecule *, AtomIndex>> walk;
    for (size_t index = 1; index <= totalAtoms; ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        walk.emplace_back(molecule, atom);
    }

    box.buildAtomIndexLookup();

    size_t different = 0;
    for (size_t index = 1; index <= totalAtoms; ++index)
    {
        const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(index);
        if (molecule != walk[index - 1].first || atom != walk[index - 1].second)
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
        molsys::Molecule molecule;
        molecule.setMoltype(MolType{1});

        for (size_t i = 0; i < nAtoms; ++i)
            molecule.addAtom(std::make_shared<molsys::Atom>());

        box.addMolecule(molecule);
    }

    box.buildAtomIndexLookup();

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            box.findMoleculeByGlobalAtomIndex(6),
        exc::UserInputException,
        "Atom index 6 out of range - total number of atoms: 5"
    );
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            box.findMoleculeByGlobalAtomIndex(0),
        exc::UserInputException,
        "Atom index 0 out of range - total number of atoms: 3"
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
        molsys::Molecule molecule;
        molecule.setMoltype(MolType{1});

        for (size_t i = 0; i < nAtoms; ++i)
            molecule.addAtom(std::make_shared<molsys::Atom>());

        box.addMolecule(molecule);
    };

    addMolecule(2);
    box.buildAtomIndexLookup();
    addMolecule(2);   // the table was built for one molecule

    const auto [molecule, atom] = box.findMoleculeByGlobalAtomIndex(4);
    EXPECT_EQ(&box.getMolecules()[1], molecule);
    EXPECT_EQ(AtomIndex{1}, atom);

    box.buildAtomIndexLookup();
    box.clearAtomIndexLookup();

    const auto [molecule2, atom2] = box.findMoleculeByGlobalAtomIndex(3);
    EXPECT_EQ(&box.getMolecules()[1], molecule2);
    EXPECT_EQ(AtomIndex{0}, atom2);
}

/**
 * @brief tests findNecessaryMoleculeTypes function
 *
 */
TEST_F(TestSimulationBox, findNecessaryMoleculeTypes)
{
    auto simulationBox = molsys::SimulationBox();
    auto molecule1     = molsys::Molecule();
    auto molecule2     = molsys::Molecule();
    auto molecule3     = molsys::Molecule();

    molecule1.setMoltype(MolType{1});
    molecule2.setMoltype(MolType{2});
    molecule3.setMoltype(MolType{3});

    simulationBox.addMolecule(molecule1);
    simulationBox.addMolecule(molecule2);
    simulationBox.addMolecule(molecule3);
    simulationBox.addMolecule(molecule2);
    simulationBox.addMolecule(molecule1);

    const auto moleculeType1 = molsys::MoleculeType(MolType{1});
    const auto moleculeType2 = molsys::MoleculeType(MolType{2});
    const auto moleculeType3 = molsys::MoleculeType(MolType{3});

    simulationBox.addMoleculeType(moleculeType1);
    simulationBox.addMoleculeType(moleculeType2);
    simulationBox.addMoleculeType(moleculeType3);

    auto necessaryMoleculeTypes = simulationBox.findNecessaryMoleculeTypes();
    EXPECT_EQ(necessaryMoleculeTypes.size(), 3);
    EXPECT_EQ(necessaryMoleculeTypes[0].getMoltype(), MolType{1});
    EXPECT_EQ(necessaryMoleculeTypes[1].getMoltype(), MolType{2});
    EXPECT_EQ(necessaryMoleculeTypes[2].getMoltype(), MolType{3});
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

    molecule1.addExternalGlobalVDWType(ExtVdwType{1});
    molecule1.addExternalGlobalVDWType(ExtVdwType{3});
    molecule1.addExternalGlobalVDWType(ExtVdwType{5});

    molecule2.addExternalGlobalVDWType(ExtVdwType{3});
    molecule2.addExternalGlobalVDWType(ExtVdwType{5});

    simulationBox.addMoleculeType(molecule1);
    simulationBox.addMoleculeType(molecule2);

    simulationBox.setupExternalToInternalGlobalVdwTypesMap();

    EXPECT_EQ(simulationBox.getExternalGlobalVdwTypes().size(), 3);
    EXPECT_EQ(
        simulationBox.getExternalGlobalVdwTypes(),
        std::vector<ExtVdwType>({ExtVdwType{1}, ExtVdwType{3}, ExtVdwType{5}})
    );

    const auto &externalToInternalMap =
        simulationBox.getExternalToInternalGlobalVDWTypes();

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
    _simulationBox->get_moleculeTypes(AtomIndex{0}).setMoltype(MolType{1});
    _simulationBox->get_moleculeTypes(AtomIndex{1}).setMoltype(MolType{2});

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
    _simulationBox->get_moleculeTypes(AtomIndex{0}).setName("mol1");
    _simulationBox->get_moleculeTypes(AtomIndex{1}).setName("mol2");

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

    molecule1.setPartialCharges(
        {0.1 * elementary_charge,
         0.2 * elementary_charge,
         0.3 * elementary_charge}
    );
    molecule2.setPartialCharges(
        {0.4 * elementary_charge, 0.5 * elementary_charge}
    );

    const auto atom1 = std::make_shared<molsys::Atom>();
    const auto atom2 = std::make_shared<molsys::Atom>();
    const auto atom3 = std::make_shared<molsys::Atom>();
    const auto atom4 = std::make_shared<molsys::Atom>();
    const auto atom5 = std::make_shared<molsys::Atom>();
    const auto atom6 = std::make_shared<molsys::Atom>();
    const auto atom7 = std::make_shared<molsys::Atom>();
    const auto atom8 = std::make_shared<molsys::Atom>();

    molsys::Molecule molecule3(MolType{1});
    molsys::Molecule molecule4(MolType{2});
    molsys::Molecule molecule5(MolType{1});

    molecule3.addAtom(atom1);
    molecule3.addAtom(atom2);
    molecule3.addAtom(atom3);
    molecule4.addAtom(atom4);
    molecule4.addAtom(atom5);
    molecule5.addAtom(atom6);
    molecule5.addAtom(atom7);
    molecule5.addAtom(atom8);

    simulationBox.addMoleculeType(molecule1);
    simulationBox.addMoleculeType(molecule2);

    simulationBox.addMolecule(molecule3);
    simulationBox.addMolecule(molecule4);
    simulationBox.addMolecule(molecule5);

    simulationBox.setPartialChargesOfMoleculesFromMoleculeTypes();

    EXPECT_EQ(
        simulationBox.getMolecule(0).getPartialCharges(),
        molecule1.getPartialCharges()
    );
    EXPECT_EQ(
        simulationBox.getMolecule(1).getPartialCharges(),
        molecule2.getPartialCharges()
    );
    EXPECT_EQ(
        simulationBox.getMolecule(2).getPartialCharges(),
        molecule1.getPartialCharges()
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

    simulationBox.addMolecule(molecule1);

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

    atom1.setForce(
        {3.0 * kcal_per_mol / angstrom,
         1.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    atom2.setForce(
        {2.0 * kcal_per_mol / angstrom,
         4.0 * kcal_per_mol / angstrom,
         -2.0 * kcal_per_mol / angstrom}
    );
    atom3.setForce(
        {1.0 * kcal_per_mol / angstrom,
         4.0 * kcal_per_mol / angstrom,
         2.0 * kcal_per_mol / angstrom}
    );

    simBox.addAtom(std::make_shared<molsys::Atom>(atom1));
    simBox.addAtom(std::make_shared<molsys::Atom>(atom2));
    simBox.addAtom(std::make_shared<molsys::Atom>(atom3));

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
        simBox.getAtom(0).getForce().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({1.0, -2.0, 0.0}),
        1e-10
    );

    EXPECT_VECTOR_NEAR(
        simBox.getAtom(1).getForce().numerical_value_in(
            kcal_per_mol / angstrom
        ),
        linalg::Vec3D({0.0, 1.0, -2.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.getAtom(2).getForce().numerical_value_in(
            kcal_per_mol / angstrom
        ),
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
    _simulationBox->getAtoms()[0]->setPositionOld(
        linalg::Vec3D{9.0, 9.0, 9.0} * angstrom
    );
    _simulationBox->getAtoms()[1]->setPositionOld(
        linalg::Vec3D{9.0, 9.0, 9.0} * angstrom
    );

    _simulationBox->updateOldPositions();

    for (const auto &atom : _simulationBox->getAtoms())
    {
        EXPECT_VECTOR_NEAR(
            atom->getPositionOld().numerical_value_in(angstrom),
            atom->getPosition().numerical_value_in(angstrom),
            1e-10
        );
    }
}

TEST_F(TestSimulationBox, copyOwnsIndependentAtoms)
{
    molsys::SimulationBox copied;
    copied.copy(*_simulationBox);

    ASSERT_EQ(copied.getNumberOfAtoms(), _simulationBox->getNumberOfAtoms());
    ASSERT_EQ(
        copied.getNumberOfMolecules(),
        _simulationBox->getNumberOfMolecules()
    );
    EXPECT_NE(&copied.getAtom(0), &_simulationBox->getAtom(0));
    EXPECT_EQ(&copied.getMolecule(0).getAtom(AtomIndex{0}), &copied.getAtom(0));

    const auto cloned = _simulationBox->clone();
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->getNumberOfAtoms(), _simulationBox->getNumberOfAtoms());
}

TEST_F(TestSimulationBox, validatesHybridIndexLists)
{
    _simulationBox->setupForcedOuterMolecules({0});
    EXPECT_TRUE(_simulationBox->getMolecule(0).isForcedOuter());
    EXPECT_THROW_MSG(
        _simulationBox->setupForcedCoreMolecules({0}),
        exc::UserInputException,
        "Ambiguous molecule index 0 - molecule cannot be in forced_core_list "
        "AND forced_layer_list/forced_outer_list at the same time"
    );

    _simulationBox->setupForcedCoreMolecules({1});
    EXPECT_TRUE(_simulationBox->getMolecule(1).isForcedCore());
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
    simBox.addMolecule(molsys::Molecule{});
    simBox.addMolecule(molsys::Molecule{});
    simBox.addMolecule(molsys::Molecule{});

    simBox.setupForcedCoreMolecules({0});
    simBox.setupForcedLayerMolecules({1});
    simBox.setupForcedOuterMolecules({2});

    EXPECT_TRUE(simBox.getMolecule(0).isForcedCore());
    EXPECT_TRUE(simBox.getMolecule(1).isForcedLayer());
    EXPECT_TRUE(simBox.getMolecule(2).isForcedOuter());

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
    type.addExternalGlobalVDWType(ExtVdwType{4});
    type.addExternalGlobalVDWType(ExtVdwType{9});
    simBox.addMoleculeType(type);

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    atom1->setExternalGlobalVDWType(ExtVdwType{4});
    atom2->setExternalGlobalVDWType(ExtVdwType{9});

    molsys::Molecule molecule(MolType{1});
    molecule.addAtom(atom1);
    molecule.addAtom(atom2);
    simBox.addMolecule(molecule);

    simBox.setupExternalToInternalGlobalVdwTypesMap();

    auto &moleculeResult = simBox.getMolecule(0);
    EXPECT_EQ(
        moleculeResult.getAtom(AtomIndex{0}).getInternalGlobalVDWType(),
        VdwType{0}
    );
    EXPECT_EQ(
        moleculeResult.getAtom(AtomIndex{1}).getInternalGlobalVDWType(),
        VdwType{1}
    );
}

TEST_F(TestSimulationBox, forceMetricsAndAtomStateUpdates)
{
    using linalg::Vec3D;

    size_t index = 1;
    for (auto &atom : _simulationBox->getAtoms())
    {
        const auto value = static_cast<double>(index++);
        atom->setVelocity(linalg::Vec3D{value, 0.0, 0.0} * angstrom / s);
        atom->setForce(
            {value * kcal_per_mol / angstrom,
             -value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom->setForceInner(
            {value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom->setForceOuter(
            {0.0 * kcal_per_mol / angstrom,
             value * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom->setQMCharge(value * elementary_charge);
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
    for (const auto &atom : _simulationBox->getAtoms())
    {
        EXPECT_EQ(atom->getForceInner(), Force3D::zero());
        EXPECT_EQ(atom->getForceOuter(), Force3D::zero());
        EXPECT_FALSE(atom->getQMCharge().has_value());
    }

    for (auto &atom : _simulationBox->getAtoms())
    {
        atom->setForceInner(
            {1.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
        atom->setForceOuter(
            {0.0 * kcal_per_mol / angstrom,
             1.0 * kcal_per_mol / angstrom,
             0.0 * kcal_per_mol / angstrom}
        );
    }
    _simulationBox->resetAllForces();
    for (const auto &atom : _simulationBox->getAtoms())
    {
        EXPECT_EQ(atom->getForce(), Force3D::zero());
        EXPECT_EQ(atom->getForceInner(), Force3D::zero());
        EXPECT_EQ(atom->getForceOuter(), Force3D::zero());
    }

    const auto      firstPosition = _simulationBox->getAtom(0).getPosition();
    GeneralSettings generalSettings;
    _simulationBox->initPositions(0.0, generalSettings);
    EXPECT_EQ(_simulationBox->getAtom(0).getPosition(), firstPosition);
}

TEST_F(TestSimulationBox, activeChargeAndEmptyForceRemoval)
{
    _simulationBox->getMolecule(0).setCharge(2);
    _simulationBox->getMolecule(1).setCharge(-1);
    _simulationBox->getMolecule(1).deactivateMolecule();
    EXPECT_EQ(_simulationBox->calcActiveMolCharge(), 2);

    molsys::SimulationBox empty;
    EXPECT_NO_THROW(empty.removeNetForce());
}

TEST_F(TestSimulationBox, removeNetForceTouchesOnlyQMAtoms)
{
    molsys::SimulationBox simBox;
    auto                  qmAtom1 = std::make_shared<molsys::Atom>();
    auto                  qmAtom2 = std::make_shared<molsys::Atom>();
    auto                  mmAtom  = std::make_shared<molsys::Atom>();

    qmAtom1->setForce(
        {3.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    qmAtom2->setForce(
        {1.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom,
         0.0 * kcal_per_mol / angstrom}
    );
    mmAtom->setActive(false);

    simBox.addAtom(qmAtom1);
    simBox.addAtom(qmAtom2);
    simBox.addAtom(mmAtom);

    simBox.removeNetForce();

    EXPECT_VECTOR_NEAR(
        qmAtom1->getForce().numerical_value_in(kcal_per_mol / angstrom),
        linalg::Vec3D({1.0, 0.0, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        qmAtom2->getForce().numerical_value_in(kcal_per_mol / angstrom),
        linalg::Vec3D({-1.0, 0.0, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        mmAtom->getForce().numerical_value_in(kcal_per_mol / angstrom),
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
        molsys::Molecule molecule;
        for (const auto xPosition : xPositions)
        {
            const auto atom = std::make_shared<molsys::Atom>();
            atom->setPosition(linalg::Vec3D{xPosition, 1.0, -2.0} * angstrom);
            molecule.addAtom(atom);
            simBox.addAtom(atom);
        }
        simBox.addMolecule(molecule);
    };

    // split molecule, a one-atom molecule across the edge, an MM molecule
    addMolecule({4.8, -4.6});
    addMolecule({-4.0});
    addMolecule({-4.9});
    simBox.getMolecule(2).deactivateMolecule();

    simBox.unwrapActiveMolecules();

    const auto expected = std::vector<double>{4.8, 5.4, 6.0, -4.9};
    for (std::size_t index = 0; index < expected.size(); ++index)
    {
        EXPECT_VECTOR_NEAR(
            simBox.getAtom(index).getPosition().numerical_value_in(angstrom),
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

    molsys::Molecule molecule;
    const auto       positions = std::vector<linalg::Vec3D>{
        {0.1, 0.2, 0.3},
        {0.7, -1.1, 0.4}
    };
    for (const auto &position : positions)
    {
        const auto atom = std::make_shared<molsys::Atom>();
        atom->setPosition(position * angstrom);
        molecule.addAtom(atom);
        simBox.addAtom(atom);
    }
    simBox.addMolecule(molecule);

    simBox.unwrapActiveMolecules();

    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        EXPECT_EQ(
            simBox.getAtom(index).getPosition(),
            positions.at(index) * angstrom
        );
    }
}
