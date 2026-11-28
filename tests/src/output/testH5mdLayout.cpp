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

#include <array>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "atom.hpp"
#include "frame.hpp"
#include "h5mdLayout.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units.hpp"
#include "vector3d.hpp"

namespace
{
    out::Frame makeFrame()
    {
        molsys::SimulationBox simulationBox;
        simulationBox.setBox(
            molsys::OrthorhombicBox{
                {10.0 * angstrom, 11.0 * angstrom, 12.0 * angstrom}
            },
            false
        );

        auto oxygen = std::make_shared<molsys::Atom>();
        oxygen->setName("O");
        oxygen->setPosition(linalg::Vec3D{12.0, 2.0, 3.0} * angstrom);
        oxygen->setVelocity(linalg::Vec3D{0.01, 0.02, 0.03} * angstrom / fs);
        oxygen->setForce(
            linalg::Vec3D{1.0, 2.0, 3.0} * kcal_per_mol / angstrom
        );
        oxygen->setPartialCharge(-0.8 * elementary_charge);

        auto dummy = std::make_shared<molsys::Atom>();
        dummy->setName("dum");

        molsys::Molecule molecule{MolType{1}};
        for (const auto &atom : {oxygen, dummy})
        {
            molecule.addAtom(atom);
            simulationBox.addAtom(atom);
        }
        simulationBox.addMolecule(molecule);

        auto frame            = out::Frame{simulationBox};
        frame.potentialEnergy = -1.5 * kcal_per_mol;
        return frame;
    }
}   // namespace

/**
 * @brief the values of each element in its H5MD unit, positions wrapped
 *
 */
TEST(TestH5mdLayout, fillsFrameValuesInElementUnits)
{
    const auto             frame = makeFrame();
    out::h5md::FrameValues values;
    values.fill(frame);

    EXPECT_EQ(
        values.boxEdges,
        (std::vector{10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 12.0})
    );
    EXPECT_EQ(
        values.position,
        (std::vector{2.0F, 2.0F, 3.0F, 0.0F, 0.0F, 0.0F})
    );
    EXPECT_EQ(
        values.velocity,
        (std::vector{0.01F, 0.02F, 0.03F, 0.0F, 0.0F, 0.0F})
    );
    EXPECT_EQ(values.force, (std::vector{1.0F, 2.0F, 3.0F, 0.0F, 0.0F, 0.0F}));
    EXPECT_EQ(values.charge, (std::vector{-0.8F, 0.0F}));
    EXPECT_EQ(values.potentialEnergy, (std::array{-1.5}));

    values.fill(frame);
    EXPECT_EQ(values.charge.size(), 2U);
}

/**
 * @brief species, atom names and box boundary of the particles group
 *
 */
TEST(TestH5mdLayout, writesParticleParameters)
{
    const auto frame = makeFrame();

    EXPECT_EQ(out::h5md::species(frame), (std::vector{8, 0}));
    EXPECT_EQ(
        out::h5md::atomNames(frame),
        (std::vector<std::string>{"O", "dum"})
    );
    EXPECT_EQ(
        out::h5md::boundary(),
        (std::vector<std::string>{"periodic", "periodic", "periodic"})
    );
}
