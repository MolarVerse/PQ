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

#include <fstream>
#include <iterator>
#include <memory>
#include <string>

#include "atom.hpp"
#include "bondConstraint.hpp"
#include "constraintSettings.hpp"
#include "constraints.hpp"
#include "constraintsSetup.hpp"
#include "engine.hpp"
#include "logOutput.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "testSetup.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    constexpr MolType kMShakeMolType{1};

    /**
     * @brief adds a two-atom molecule to the engine's simulation box and
     * sets up a 10x10x10 orthorhombic box so that distance/PBC
     * calculations are well defined
     */
    void addDiatomicMolecule(
        molsys::SimulationBox &simulationBox,
        const Pos3D           &position1,
        const Pos3D           &position2
    )
    {
        molsys::Molecule molecule;

        auto atom1 = std::make_shared<molsys::Atom>();
        atom1->setPosition(position1);
        atom1->setMass(1.0 * g_per_mol);
        molecule.addAtom(atom1);
        simulationBox.addAtom(atom1);

        auto atom2 = std::make_shared<molsys::Atom>();
        atom2->setPosition(position2);
        atom2->setMass(1.0 * g_per_mol);
        molecule.addAtom(atom2);
        simulationBox.addAtom(atom2);

        simulationBox.addMolecule(molecule);

        molsys::OrthorhombicBox orthoBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        };
        simulationBox.setBox(orthoBox, false);
    }

    /**
     * @brief adds a bond constraint between the two atoms of the last
     * molecule added to the engine's simulation box
     */
    void addBondConstraintToLastMolecule(
        engine::Engine        &engine,
        molsys::SimulationBox &simulationBox,
        Distance               bondLength
    )
    {
        auto &molecule = simulationBox.getMolecules().back();

        const constraints::BondConstraint bondConstraint(
            &molecule,
            &molecule,
            AtomIndex{0},
            AtomIndex{1},
            bondLength
        );

        engine.get_constraints().addBondConstraint(bondConstraint);
    }

    /**
     * @brief registers the M-Shake molecule type (matching
     * tests/data/constraintsSetup/mshake.dat) with the engine and adds a
     * single real molecule of that type to the simulation box
     */
    void setupMShakeMoleculeType(molsys::SimulationBox &simulationBox)
    {
        molsys::MoleculeType moleculeType{kMShakeMolType};
        moleculeType.setNumberOfAtoms(2);
        moleculeType.addAtomName("H");
        moleculeType.addAtomName("O");
        simulationBox.addMoleculeType(moleculeType);

        molsys::Molecule molecule;
        molecule.setMoltype(kMShakeMolType);

        auto atom1 = std::make_shared<molsys::Atom>();
        atom1->setPosition(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
        molecule.addAtom(atom1);
        simulationBox.addAtom(atom1);

        auto atom2 = std::make_shared<molsys::Atom>();
        atom2->setPosition(linalg::Vec3D{1.0, 0.0, 0.0} * angstrom);
        molecule.addAtom(atom2);
        simulationBox.addAtom(atom2);

        simulationBox.addMolecule(molecule);

        molsys::OrthorhombicBox orthoBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        };
        simulationBox.setBox(orthoBox, false);
    }
}   // namespace

/**
 * @brief tests that setup() calculates the shake reference bond vector and
 * reduces the degrees of freedom by the number of shake bond constraints
 */
TEST_F(TestSetup, constraintsSetupComputesRefBondLengthsForShake)
{
    _settings->constraintSettings.activateShakeByUser();

    addDiatomicMolecule(
        _simulationBox,
        linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{1.0, 0.0, 0.0} * angstrom
    );
    addBondConstraintToLastMolecule(*_engine, _simulationBox, 1.0 * angstrom);

    _simulationBox.setDegreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_engine,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    const auto &constraints = _engine->get_constraints();

    EXPECT_EQ(
        constraints.getBondConstraints()[0].getShakeDistanceRef(),
        linalg::Vec3D(-1.0, 0.0, 0.0) * angstrom
    );
    EXPECT_EQ(constraints.getNumberOfBondConstraints(), 1);
    EXPECT_EQ(_simulationBox.getDegreesOfFreedom(), 9);
}

/**
 * @brief tests that setup() reads the M-Shake file, initializes M-Shake and
 * reduces the degrees of freedom by the number of M-Shake bond constraints
 */
TEST_F(TestSetup, constraintsSetupRunsMShakeAndReducesDegreesOfFreedom)
{
    _settings->constraintSettings.activateMShakeByUser();
    _settings->fileSettings.set_mShakeFileByUser(
        "data/constraintsSetup/mshake.dat"
    );

    setupMShakeMoleculeType(_simulationBox);

    _simulationBox.setDegreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_engine,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    const auto &constraints = _engine->get_constraints();

    EXPECT_EQ(constraints.getMShakeReferences().size(), 1);
    EXPECT_EQ(constraints.getNumberOfMShakeConstraints(_simulationBox), 1);
    EXPECT_EQ(_simulationBox.getDegreesOfFreedom(), 9);
}

/**
 * @brief tests that setup() is a no-op with respect to constraints and
 * degrees of freedom when neither shake nor M-Shake is activated and no
 * bond constraints have been added
 */
TEST_F(TestSetup, constraintsSetupNoOpWhenNoConstraintsActive)
{
    _simulationBox.setDegreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_engine,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    const auto &constraints = _engine->get_constraints();

    EXPECT_EQ(constraints.getNumberOfBondConstraints(), 0);
    EXPECT_TRUE(constraints.getMShakeReferences().empty());
    EXPECT_EQ(_simulationBox.getDegreesOfFreedom(), 10);
}

/**
 * @brief tests that the setupConstraints wrapper function does not touch the
 * degrees of freedom when no constraint algorithm is activated
 */
TEST_F(TestSetup, setupConstraintsWrapperSkipsWhenInactive)
{
    _simulationBox.setDegreesOfFreedom(5);

    EXPECT_NO_THROW(
        setup::setupConstraints(*_settings, *_engine, _simulationBox)
    );

    EXPECT_EQ(_simulationBox.getDegreesOfFreedom(), 5);
}

/**
 * @brief tests that the setupConstraints wrapper function delegates to
 * ConstraintsSetup and reduces the degrees of freedom when shake is active
 */
TEST_F(TestSetup, setupConstraintsWrapperRunsWhenShakeActive)
{
    _settings->constraintSettings.activateShakeByUser();

    addDiatomicMolecule(
        _simulationBox,
        linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
        linalg::Vec3D{1.0, 0.0, 0.0} * angstrom
    );
    addBondConstraintToLastMolecule(*_engine, _simulationBox, 1.0 * angstrom);

    _simulationBox.setDegreesOfFreedom(10);

    EXPECT_NO_THROW(
        setup::setupConstraints(*_settings, *_engine, _simulationBox)
    );

    const auto &constraints = _engine->get_constraints();

    EXPECT_EQ(
        constraints.getBondConstraints()[0].getShakeDistanceRef(),
        linalg::Vec3D(-1.0, 0.0, 0.0) * angstrom
    );
    EXPECT_EQ(_simulationBox.getDegreesOfFreedom(), 9);
}

/**
 * @brief tests that the setup log reports the tolerances and maximum numbers
 * of iterations of the constraint settings
 */
TEST_F(TestSetup, constraintsSetupLogsToleranceAndMaxIterOfSettings)
{
    auto &constraintSettings = _settings->constraintSettings;
    constraintSettings.activateShakeByUser();
    constraintSettings.set_shakeToleranceByUser(1e-5);
    constraintSettings.set_rattleToleranceByUser(1e-4 * g_per_mol / s);
    constraintSettings.set_shakeMaxIterByUser(37);
    constraintSettings.set_rattleMaxIterByUser(41);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_engine,
        _simulationBox
    );
    constraintsSetup.writeTolerance();
    constraintsSetup.writeMaxIter();
    auto &logOutput = out::LogOutput::get();
    logOutput.close();

    std::ifstream     log(logOutput.get_fileName());
    const std::string content(
        (std::istreambuf_iterator<char>(log)),
        std::istreambuf_iterator<char>()
    );

    EXPECT_NE(content.find("SHAKE Tolerance:  1e-05"), std::string::npos);
    EXPECT_NE(content.find("RATTLE Tolerance: 1e-04"), std::string::npos);
    EXPECT_NE(content.find("SHAKE Max Iter:  37"), std::string::npos);
    EXPECT_NE(content.find("RATTLE Max Iter: 41"), std::string::npos);
}
