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
#include "logOutput.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "settings.hpp"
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
        auto &simBox = simulationBox;

        molsys::Molecule molecule{MolType{0}};

        molsys::Atom atom1;
        atom1.set_position(position1);
        atom1.set_mass(1.0 * g_per_mol);

        molsys::Atom atom2;
        atom2.set_position(position2);
        atom2.set_mass(1.0 * g_per_mol);

        simBox.addMolecule({.molecule = molecule, .atoms = {atom1, atom2}});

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
        constraints::Constraints &constraints,
        molsys::SimulationBox    &simulationBox,
        Distance                  bondLength
    )
    {
        auto &simBox = simulationBox;
        auto  molecule =
            simBox.getMolView(MoleculeIndex{simBox.getNumberOfMolecules() - 1});

        const constraints::BondConstraint bondConstraint(
            molecule,
            molecule,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            bondLength
        );

        constraints.addBondConstraint(bondConstraint);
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
        moleculeType.add_atomNames("H");
        moleculeType.add_atomNames("O");
        simulationBox.add_moleculeTypes(moleculeType);

        molsys::Molecule molecule{MolType{0}};
        molecule.set_moltype(kMShakeMolType);

        molsys::Atom atom1;
        atom1.set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);

        molsys::Atom atom2;
        atom2.set_position(linalg::Vec3D{1.0, 0.0, 0.0} * angstrom);

        simulationBox.addMolecule(
            {.molecule = molecule, .atoms = {atom1, atom2}}
        );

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
    addBondConstraintToLastMolecule(
        *_constraints,
        _simulationBox,
        1.0 * angstrom
    );

    auto &simBox = _simulationBox;
    simBox.set_degreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_constraints,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    EXPECT_EQ(
        _constraints->getBondConstraints()[0].getShakeDistanceRef(),
        linalg::Vec3D(-1.0, 0.0, 0.0) * angstrom
    );
    EXPECT_EQ(_constraints->getNumberOfBondConstraints(), 1);
    EXPECT_EQ(_simulationBox.get_degreesOfFreedom(), 9);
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

    auto &simBox = _simulationBox;
    simBox.set_degreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_constraints,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    const auto &constraints = *_constraints;

    EXPECT_EQ(constraints.getMShakeReferences().size(), 1);
    EXPECT_EQ(constraints.getNumberOfMShakeConstraints(simBox), 1);
    EXPECT_EQ(simBox.get_degreesOfFreedom(), 9);
}

/**
 * @brief tests that setup() is a no-op with respect to constraints and
 * degrees of freedom when neither shake nor M-Shake is activated and no
 * bond constraints have been added
 */
TEST_F(TestSetup, constraintsSetupNoOpWhenNoConstraintsActive)
{
    auto &simBox = _simulationBox;
    simBox.set_degreesOfFreedom(10);

    setup::ConstraintsSetup constraintsSetup(
        *_settings,
        *_constraints,
        _simulationBox
    );
    EXPECT_NO_THROW(constraintsSetup.setup());

    const auto &constraints = *_constraints;

    EXPECT_EQ(constraints.getNumberOfBondConstraints(), 0);
    EXPECT_TRUE(constraints.getMShakeReferences().empty());
    EXPECT_EQ(simBox.get_degreesOfFreedom(), 10);
}

/**
 * @brief tests that the setupConstraints wrapper function does not touch the
 * degrees of freedom when no constraint algorithm is activated
 */
TEST_F(TestSetup, setupConstraintsWrapperSkipsWhenInactive)
{
    auto &simBox = _simulationBox;
    simBox.set_degreesOfFreedom(5);

    EXPECT_NO_THROW(
        setup::setupConstraints(*_settings, *_constraints, _simulationBox)
    );

    EXPECT_EQ(simBox.get_degreesOfFreedom(), 5);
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
    addBondConstraintToLastMolecule(
        *_constraints,
        _simulationBox,
        1.0 * angstrom
    );

    _simulationBox.set_degreesOfFreedom(10);

    EXPECT_NO_THROW(
        setup::setupConstraints(*_settings, *_constraints, _simulationBox)
    );

    EXPECT_EQ(
        _constraints->getBondConstraints()[0].getShakeDistanceRef(),
        linalg::Vec3D(-1.0, 0.0, 0.0) * angstrom
    );
    EXPECT_EQ(_simulationBox.get_degreesOfFreedom(), 9);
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
        *_constraints,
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
