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

#include "atom.hpp"
#include "molsysUtils.hpp"
#include "orthorhombicBox.hpp"
#include "units/units.hpp"

namespace
{
    constexpr double TOLERANCE = 1e-12;

    struct AtomSpec
    {
        double x;
        double weightInGPerMol;
    };

    std::vector<std::shared_ptr<molsys::Atom>> makeAtoms(
        const std::vector<AtomSpec> &specs
    )
    {
        std::vector<std::shared_ptr<molsys::Atom>> atoms;
        atoms.reserve(specs.size());
        for (const auto &spec : specs)
        {
            auto atom = std::make_shared<molsys::Atom>();
            atom->set_position(linalg::Vec3D{spec.x, 0.0, 0.0} * angstrom);
            atom->set_mass(spec.weightInGPerMol * g_per_mol);
            atoms.push_back(atom);
        }
        return atoms;
    }

    std::vector<molsys::Atom *> rawPointers(
        const std::vector<std::shared_ptr<molsys::Atom>> &atoms
    )
    {
        std::vector<molsys::Atom *> pointers;
        pointers.reserve(atoms.size());
        for (const auto &atom : atoms)
        {
            pointers.push_back(atom.get());
        }
        return pointers;
    }

    molsys::OrthorhombicBox makeBox()
    {
        return molsys::OrthorhombicBox(
            linalg::Vec3D{10.0, 10.0, 10.0} * angstrom
        );
    }

    void expectPosition(
        const Pos3D &position,
        double       xValue,
        double       yValue,
        double       zValue
    )
    {
        EXPECT_NEAR(
            position[0].numerical_value_in(angstrom),
            xValue,
            TOLERANCE
        );
        EXPECT_NEAR(
            position[1].numerical_value_in(angstrom),
            yValue,
            TOLERANCE
        );
        EXPECT_NEAR(
            position[2].numerical_value_in(angstrom),
            zValue,
            TOLERANCE
        );
    }
}   // namespace

TEST(TestMolsysUtils, centerOfMassWithoutReferenceIsThePlainWeightedMean)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0}, {.x = 0.5, .weightInGPerMol = 3.0}}
    );
    const auto box = makeBox();

    const auto center =
        molsys::calcCenter<molsys::CenterType::CenterOfMass>(atoms, box);

    // no periodic image is taken: (1 * 9.5 + 3 * 0.5) / 4
    expectPosition(center, 2.75, 0.0, 0.0);
}

TEST(TestMolsysUtils, centerOfMassWithTheGivenTotalMassEqualsTheSummedOne)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0},
         {.x = 0.5, .weightInGPerMol = 3.0},
         {.x = 4.0, .weightInGPerMol = 2.0}}
    );
    const auto box = makeBox();

    const auto summed =
        molsys::calcCenter<molsys::CenterType::CenterOfMass>(atoms, box);
    const auto given = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        atoms,
        box,
        6.0 * g_per_mol
    );

    // (1 * 9.5 + 3 * 0.5 + 2 * 4.0) / 6
    expectPosition(summed, 19.0 / 6.0, 0.0, 0.0);
    expectPosition(given, 19.0 / 6.0, 0.0, 0.0);
}

TEST(TestMolsysUtils, centerOfMassUsesTheGivenTotalMassWithoutSummingUp)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0}, {.x = 0.5, .weightInGPerMol = 3.0}}
    );
    const auto box = makeBox();

    const auto center = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        atoms,
        box,
        8.0 * g_per_mol
    );

    // the given mass is taken as it is: (1 * 9.5 + 3 * 0.5) / 8
    expectPosition(center, 11.0 / 8.0, 0.0, 0.0);
}

TEST(TestMolsysUtils, centerOfMassWithReferenceUsesTheMinimumImage)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0}, {.x = 0.5, .weightInGPerMol = 3.0}}
    );
    const auto box = makeBox();

    const auto center = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        atoms,
        box,
        atoms[0]->get_position()
    );

    // the second atom is one angstrom behind the first one across the
    // boundary: 9.5 + (3 * 1) / 4 = 10.25, wrapped to 0.25
    expectPosition(center, 0.25, 0.0, 0.0);
}

TEST(TestMolsysUtils, centerOfMassInsideTheBoxDoesNotDependOnTheReference)
{
    const auto atoms = makeAtoms(
        {{.x = 2.0, .weightInGPerMol = 1.0}, {.x = 4.0, .weightInGPerMol = 3.0}}
    );
    const auto box = makeBox();

    const auto first = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        atoms,
        box,
        atoms[0]->get_position()
    );
    const auto second = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        atoms,
        box,
        atoms[1]->get_position()
    );
    const auto plain =
        molsys::calcCenter<molsys::CenterType::CenterOfMass>(atoms, box);

    expectPosition(first, 3.5, 0.0, 0.0);
    expectPosition(second, 3.5, 0.0, 0.0);
    expectPosition(plain, 3.5, 0.0, 0.0);
}

TEST(TestMolsysUtils, centerOfMassOfRawAndSharedPointersAgree)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0},
         {.x = 0.5, .weightInGPerMol = 3.0},
         {.x = 9.0, .weightInGPerMol = 2.0}}
    );
    const auto pointers = rawPointers(atoms);
    const auto box      = makeBox();
    const auto ref      = atoms[0]->get_position();

    const auto fromShared =
        molsys::calcCenter<molsys::CenterType::CenterOfMass>(atoms, box, ref);
    const auto fromRaw = molsys::calcCenter<molsys::CenterType::CenterOfMass>(
        pointers,
        box,
        ref
    );

    expectPosition(
        fromRaw,
        fromShared[0].numerical_value_in(angstrom),
        0.0,
        0.0
    );
}

TEST(TestMolsysUtils, geometricalCenterIgnoresTheMasses)
{
    const auto atoms = makeAtoms(
        {{.x = 9.0, .weightInGPerMol = 1.0},
         {.x = 0.5, .weightInGPerMol = 100.0}}
    );
    const auto pointers = rawPointers(atoms);
    const auto box      = makeBox();

    const auto center =
        molsys::calcCenter<molsys::CenterType::GeometricalCenter>(
            pointers,
            box,
            atoms[0]->get_position()
        );

    // displacements 0 and 1.5 from the first atom: 9 + 0.75 = 9.75 -> -0.25
    expectPosition(center, -0.25, 0.0, 0.0);
}

TEST(TestMolsysUtils, fullBlownCenterOfMassHasDisplacementsAndMassFractions)
{
    const auto atoms = makeAtoms(
        {{.x = 9.5, .weightInGPerMol = 1.0}, {.x = 0.5, .weightInGPerMol = 3.0}}
    );
    const auto pointers = rawPointers(atoms);
    const auto box      = makeBox();

    const auto result =
        molsys::calcCenterFullBlown<molsys::CenterType::CenterOfMass>(
            pointers,
            box,
            atoms[0]->get_position()
        );

    expectPosition(result.center, 0.25, 0.0, 0.0);

    ASSERT_EQ(result.displacements.size(), 2);
    expectPosition(result.displacements[0], 0.0, 0.0, 0.0);
    expectPosition(result.displacements[1], 1.0, 0.0, 0.0);

    ASSERT_EQ(result.weights.size(), 2);
    EXPECT_NEAR(
        result.weights[0].numerical_value_in(mp_units::one),
        0.25,
        TOLERANCE
    );
    EXPECT_NEAR(
        result.weights[1].numerical_value_in(mp_units::one),
        0.75,
        TOLERANCE
    );
}

TEST(TestMolsysUtils, fullBlownGeometricalCenterHasEqualWeights)
{
    const auto atoms = makeAtoms(
        {{.x = 1.0, .weightInGPerMol = 1.0},
         {.x = 2.0, .weightInGPerMol = 5.0},
         {.x = 6.0, .weightInGPerMol = 2.0}}
    );
    const auto pointers = rawPointers(atoms);
    const auto box      = makeBox();

    const auto result =
        molsys::calcCenterFullBlown<molsys::CenterType::GeometricalCenter>(
            pointers,
            box,
            atoms[0]->get_position()
        );

    expectPosition(result.center, 3.0, 0.0, 0.0);

    ASSERT_EQ(result.weights.size(), 3);
    for (const auto &weight : result.weights)
    {
        EXPECT_NEAR(
            weight.numerical_value_in(mp_units::one),
            1.0 / 3.0,
            TOLERANCE
        );
    }
}
