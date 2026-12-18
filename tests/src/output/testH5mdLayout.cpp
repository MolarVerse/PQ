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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "atom.hpp"
#include "frame.hpp"
#include "h5mdLayout.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"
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
        oxygen->set_name("O");
        oxygen->set_position(linalg::Vec3D{12.0, 2.0, 3.0} * angstrom);
        oxygen->set_velocity(linalg::Vec3D{0.01, 0.02, 0.03} * angstrom / fs);
        oxygen->set_force(
            linalg::Vec3D{1.0, 2.0, 3.0} * kcal_per_mol / angstrom
        );
        oxygen->set_partialCharge(-0.8 * elementary_charge);

        auto dummy = std::make_shared<molsys::Atom>();
        dummy->set_name("dum");

        molsys::Molecule molecule{MolType{1}};
        for (const auto &atom : {oxygen, dummy})
        {
            molecule.add_atoms(atom);
            simulationBox.add_atoms(atom);
        }
        simulationBox.add_molecules(molecule);

        auto frame            = out::Frame{simulationBox};
        frame.potentialEnergy = -1.5 * kcal_per_mol;
        return frame;
    }

    std::vector<double> fill(
        const std::vector<out::h5md::Group> &groups,
        std::string_view                     name,
        const out::Frame                    &frame,
        const OutputUnits                   &outputUnits
    )
    {
        std::vector<double> values{99.0};
        for (const auto &group : groups)
        {
            for (const auto &element : group.elements)
            {
                if (element.name == name)
                {
                    element.fill(frame, outputUnits, values);
                }
            }
        }

        return values;
    }

    std::string unitOf(
        const std::vector<out::h5md::Group> &groups,
        std::string_view                     name
    )
    {
        for (const auto &group : groups)
        {
            for (const auto &element : group.elements)
            {
                if (element.name == name)
                {
                    return element.unit;
                }
            }
        }

        return {};
    }

    void expectNear(
        const std::vector<double> &values,
        const std::vector<double> &expected
    )
    {
        ASSERT_EQ(values.size(), expected.size());
        for (std::size_t index = 0; index < values.size(); ++index)
        {
            const auto tolerance =
                1e-12 * std::max(1.0, std::abs(expected[index]));
            EXPECT_NEAR(values[index], expected[index], tolerance) << index;
        }
    }
}   // namespace

/**
 * @brief the values of each element in the H5MD default units, positions
 * wrapped
 *
 */
TEST(TestH5mdLayout, fillsElementValuesInTheirUnits)
{
    const auto  frame  = makeFrame();
    const auto &units  = H5MDUnitDefaults;
    const auto  groups = out::h5md::frameGroups(units);

    expectNear(
        fill(groups, "edges", frame, units),
        {10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 12.0}
    );
    expectNear(
        fill(groups, "position", frame, units),
        {2.0, 2.0, 3.0, 0.0, 0.0, 0.0}
    );
    expectNear(
        fill(groups, "velocity", frame, units),
        {0.01, 0.02, 0.03, 0.0, 0.0, 0.0}
    );
    expectNear(
        fill(groups, "force", frame, units),
        {1.0, 2.0, 3.0, 0.0, 0.0, 0.0}
    );
    expectNear(fill(groups, "charge", frame, units), {-0.8, 0.0});
    expectNear(fill(groups, "potential_energy", frame, units), {-1.5});

    EXPECT_EQ(unitOf(groups, "edges"), "Angstrom");
    EXPECT_EQ(unitOf(groups, "position"), "Angstrom");
    EXPECT_EQ(unitOf(groups, "velocity"), "Angstrom fs-1");
    EXPECT_EQ(unitOf(groups, "force"), "kcal mol-1 Angstrom-1");
    EXPECT_EQ(unitOf(groups, "charge"), "e");
    EXPECT_EQ(unitOf(groups, "potential_energy"), "kcal mol-1");
}

/**
 * @brief user output units change the values and the unit labels
 *
 */
TEST(TestH5mdLayout, followsTheOutputUnits)
{
    const auto frame = makeFrame();

    auto units     = H5MDUnitDefaults;
    units.box      = UnitChoice<"nm", mstd::units::nm>{};
    units.position = UnitChoice<"nm", mstd::units::nm>{};
    units.velocity =
        UnitChoice<"Angstrom s-1", mstd::units::angstrom / mstd::units::s>{};
    units.force = UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>{};

    const auto groups = out::h5md::frameGroups(units);

    expectNear(
        fill(groups, "edges", frame, units),
        {1.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.2}
    );
    expectNear(
        fill(groups, "position", frame, units),
        {0.2, 0.2, 0.3, 0.0, 0.0, 0.0}
    );

    const auto velocity = fill(groups, "velocity", frame, units);
    expectNear(velocity, {0.01e15, 0.02e15, 0.03e15, 0.0, 0.0, 0.0});

    const auto force = fill(groups, "force", frame, units);
    ASSERT_EQ(force.size(), 6U);
    EXPECT_NEAR(force[0], 0.0433641, 1e-6);
    EXPECT_NEAR(force[1], 0.0867282, 1e-6);
    EXPECT_NEAR(force[2], 0.1300923, 1e-6);

    EXPECT_EQ(unitOf(groups, "edges"), "nm");
    EXPECT_EQ(unitOf(groups, "position"), "nm");
    EXPECT_EQ(unitOf(groups, "velocity"), "Angstrom s-1");
    EXPECT_EQ(unitOf(groups, "force"), "eV Angstrom-1");
}

/**
 * @brief species and atom names of the first frame, under their groups
 *
 */
TEST(TestH5mdLayout, readsDatasetsOfTheFirstFrame)
{
    const auto frame = makeFrame();

    std::vector<std::string> paths;
    for (const auto &group : out::h5md::frameGroups(H5MDUnitDefaults))
    {
        for (const auto &dataset : group.datasets)
        {
            paths.push_back(out::h5md::path(group, dataset.name));

            const auto values = dataset.read(frame);
            if (dataset.name == "species")
            {
                EXPECT_EQ(
                    std::get<std::vector<int>>(values),
                    (std::vector{8, 0})
                );
            }
            else
            {
                EXPECT_EQ(
                    std::get<std::vector<std::string>>(values),
                    (std::vector<std::string>{"O", "dum"})
                );
            }
        }
    }

    EXPECT_EQ(
        paths,
        (std::vector<std::string>{
            "particles/all/species",
            "parameters/atom_names"
        })
    );
}

/**
 * @brief header groups come before their children
 *
 */
TEST(TestH5mdLayout, listsFileGroupsParentsFirst)
{
    std::vector<std::string_view> paths;
    for (const auto &group : out::h5md::fileGroups())
    {
        paths.push_back(group.path);
    }

    EXPECT_EQ(
        paths,
        (std::vector<std::string_view>{"h5md", "h5md/author", "h5md/creator"})
    );
}

/**
 * @brief value shape per frame and the units of the series
 *
 */
TEST(TestH5mdLayout, describesElementSeries)
{
    const out::h5md::Element element{
        .name        = "force",
        .unit        = "kcal mol-1 Angstrom-1",
        .precision   = out::h5md::Precision::FLOAT32,
        .perAtom     = true,
        .spatialAxes = 1,
        .fill        = nullptr
    };

    EXPECT_EQ(
        out::h5md::frameShape(element, 4),
        (std::vector<std::size_t>{4, 3})
    );

    auto box        = element;
    box.perAtom     = false;
    box.spatialAxes = 2;
    EXPECT_EQ(out::h5md::frameShape(box, 4), (std::vector<std::size_t>{3, 3}));

    auto scalar        = box;
    scalar.spatialAxes = 0;
    EXPECT_TRUE(out::h5md::frameShape(scalar, 4).empty());

    const auto series = out::h5md::elementSeries(element);
    EXPECT_EQ(series.step.name, "step");
    EXPECT_TRUE(series.step.attributes.empty());
    EXPECT_EQ(series.time.name, "time");
    ASSERT_EQ(series.time.attributes.size(), 1U);
    EXPECT_EQ(std::get<std::string>(series.time.attributes[0].value), "fs");
    EXPECT_EQ(series.value.name, "value");
    ASSERT_EQ(series.value.attributes.size(), 1U);
    EXPECT_EQ(series.value.attributes[0].name, "unit");
    EXPECT_EQ(
        std::get<std::string>(series.value.attributes[0].value),
        "kcal mol-1 Angstrom-1"
    );
}
