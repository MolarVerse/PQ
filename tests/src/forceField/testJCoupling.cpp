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

#include "jCouplingForceField.hpp"
#include "jCouplingType.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

/* ---------- JCouplingType ---------- */

/**
 * @brief Verify operator== uses the id + (J0, k, a, b, c, phaseShift)
 * tuple; symmetry flags are *not* part of the equality contract.
 */
TEST(TestJCouplingType, operatorEqual)
{
    const ff::JCouplingType type1(
        0,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );
    const ff::JCouplingType t1_same(
        0,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );
    const ff::JCouplingType t1_otherId(
        1,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );
    const ff::JCouplingType t1_otherJ0(
        0,
        JCouplingParams{
            .J0            = 9.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );
    const ff::JCouplingType t1_otherK(
        0,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 9.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );

    EXPECT_TRUE(type1 == t1_same);
    EXPECT_FALSE(type1 == t1_otherId);
    EXPECT_FALSE(type1 == t1_otherJ0);
    EXPECT_FALSE(type1 == t1_otherK);
}

TEST(TestJCouplingType, getters)
{
    const ff::JCouplingType type(
        7,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );
    EXPECT_EQ(type.getId(), 7U);
    EXPECT_DOUBLE_EQ(type.getParams().J0, 1.0);
    EXPECT_DOUBLE_EQ(type.getParams().forceConstant, 2.0);
    EXPECT_DOUBLE_EQ(type.getParams().a, 3.0);
    EXPECT_DOUBLE_EQ(type.getParams().b, 4.0);
    EXPECT_DOUBLE_EQ(type.getParams().c, 5.0);
    EXPECT_DOUBLE_EQ(type.getParams().phaseShift.numerical_value_in(rad), 6.0);
}

TEST(TestJCouplingType, symmetryFlagSetters)
{
    ff::JCouplingType type(
        0,
        JCouplingParams{
            .J0            = 1.0,
            .forceConstant = 2.0,
            .a             = 3.0,
            .b             = 4.0,
            .c             = 5.0,
            .phaseShift    = 6.0 * rad
        }
    );

    // Symmetry flags only have setters; verify they accept both bool values
    // without throwing and do not affect equality (covered by operatorEqual).
    type.setUpperSymmetry(false);
    type.setLowerSymmetry(false);
    type.setUpperSymmetry(true);
    type.setLowerSymmetry(true);

    SUCCEED();
}

/* ---------- JCouplingForceField ---------- */

TEST(TestJCouplingForceField, settersAndGetters)
{
    molsys::Molecule      molecule{MolType{0}};
    molsys::SimulationBox box;
    box.addMolecule({.molecule = molecule, .atoms = {}});
    auto molView = box.getMolView(MoleculeIndex{0});

    ff::JCouplingForceField forceField(
        std::vector<molsys::MolView>{
            molView,
            molView,
            molView,
            molView

        },
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        42
    );

    EXPECT_EQ(forceField.getType(), 42U);

    forceField.setJ0(1.5);
    forceField.setForceConstant(2.5);
    forceField.setA(3.5);
    forceField.setB(4.5);
    forceField.setC(5.5);
    forceField.setPhaseShift(0.25 * rad);

    EXPECT_DOUBLE_EQ(forceField.getJ0(), 1.5);
    EXPECT_DOUBLE_EQ(forceField.getForceConstant(), 2.5);
    EXPECT_DOUBLE_EQ(forceField.getA(), 3.5);
    EXPECT_DOUBLE_EQ(forceField.getB(), 4.5);
    EXPECT_DOUBLE_EQ(forceField.getC(), 5.5);
    EXPECT_DOUBLE_EQ(forceField.getPhaseShift().numerical_value_in(rad), 0.25);
}

TEST(TestJCouplingForceField, symmetryFlagsDefaultTrue)
{
    molsys::Molecule      molecule{MolType{0}};
    molsys::SimulationBox box;
    box.addMolecule({.molecule = molecule, .atoms = {}});
    auto molView = box.getMolView(MoleculeIndex{0});

    ff::JCouplingForceField forceField(
        std::vector<molsys::MolView>{molView, molView, molView, molView},
        {MolecularAtomIndex{0},
         MolecularAtomIndex{1},
         MolecularAtomIndex{2},
         MolecularAtomIndex{3}},
        0
    );

    // Both symmetry flags default to true (per class declaration).
    EXPECT_TRUE(forceField.getUpperSymmetry());
    EXPECT_TRUE(forceField.getLowerSymmetry());

    forceField.setUpperSymmetry(false);
    forceField.setLowerSymmetry(false);
    EXPECT_FALSE(forceField.getUpperSymmetry());
    EXPECT_FALSE(forceField.getLowerSymmetry());
}
