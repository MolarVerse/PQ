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

#include <string>
#include <tuple>

#include "unitSettings.hpp"

namespace
{
    using Labels = std::tuple<
        std::string,
        std::string,
        std::string,
        std::string,
        std::string,
        std::string,
        std::string>;

    /// input spelling of every unit of the output units
    Labels labels(const OutputUnits &units)
    {
        constexpr auto style = UnitLabelStyle::Input;

        return {
            unitLabel(units.box, style),
            unitLabel(units.position, style),
            unitLabel(units.velocity, style),
            unitLabel(units.force, style),
            unitLabel(units.angle, style),
            unitLabel(units.momentum, style),
            unitLabel(units.angularMomentum, style)
        };
    }

    OutputUnits customUnits()
    {
        return OutputUnits{
            .box      = UnitChoice<"nm", mstd::units::nm>{},
            .position = UnitChoice<"Bohr", mstd::units::bohr>{},
            .velocity = UnitChoice<
                "Angstrom fs-1",
                mstd::units::angstrom / mstd::units::fs>{},
            .force = UnitChoice<
                "eV Angstrom-1",
                mstd::units::electronvolt / mstd::units::angstrom>{},
            .angle    = UnitChoice<"rad", mstd::units::rad>{},
            .momentum = UnitChoice<
                "sqrt(eV/amu) g mol-1",
                sqrt(mstd::units::electronvolt / mstd::units::amu) *
                    mstd::units::g / mstd::units::mol>{},
            .angularMomentum = UnitChoice<
                "g mol-1 Angstrom2 fs-1",
                mstd::units::g / mstd::units::mol * mstd::units::angstrom *
                    mstd::units::angstrom / mstd::units::fs>{}
        };
    }
}   // namespace

/**
 * @brief without user input every format uses its own defaults
 */
TEST(TestUnitSettings, defaultsPerFormat)
{
    const UnitSettings unitSettings;

    EXPECT_EQ(
        labels(unitSettings.getPQOutputUnits()),
        Labels(
            "Angstrom",
            "Angstrom",
            "Angstrom s-1",
            "kcal mol-1 Angstrom-1",
            "deg",
            "g mol-1 Angstrom fs-1",
            "g mol-1 Angstrom2 fs-1"
        )
    );
    EXPECT_EQ(
        labels(unitSettings.getAseOutputUnits()),
        Labels(
            "Angstrom",
            "Angstrom",
            "Angstrom fs-1",
            "eV Angstrom-1",
            "deg",
            "sqrt(eV/amu) g mol-1",
            "g mol-1 Angstrom2 fs-1"
        )
    );
    EXPECT_EQ(
        labels(unitSettings.getH5MDOutputUnits()),
        Labels(
            "Angstrom",
            "Angstrom",
            "Angstrom fs-1",
            "kcal mol-1 Angstrom-1",
            "deg",
            "g mol-1 Angstrom fs-1",
            "g mol-1 Angstrom2 fs-1"
        )
    );
}

/**
 * @brief the defaults match the exposed default constants
 */
TEST(TestUnitSettings, defaultsMatchConstants)
{
    const UnitSettings unitSettings;

    EXPECT_EQ(labels(unitSettings.getPQOutputUnits()), labels(PQUnitDefaults));
    EXPECT_EQ(
        labels(unitSettings.getAseOutputUnits()),
        labels(AseUnitDefaults)
    );
    EXPECT_EQ(
        labels(unitSettings.getH5MDOutputUnits()),
        labels(H5MDUnitDefaults)
    );
}

/**
 * @brief the H5MD file labels of the defaults are the input spellings
 */
TEST(TestUnitSettings, defaultH5mdLabels)
{
    const UnitSettings unitSettings;
    const auto         units = unitSettings.getH5MDOutputUnits();

    EXPECT_EQ(unitLabel(units.box, UnitLabelStyle::H5MD), "Angstrom");
    EXPECT_EQ(unitLabel(units.velocity, UnitLabelStyle::H5MD), "Angstrom fs-1");
    EXPECT_EQ(
        unitLabel(units.force, UnitLabelStyle::H5MD),
        "kcal mol-1 Angstrom-1"
    );
}

/**
 * @brief a user choice replaces the defaults of all output formats
 */
TEST(TestUnitSettings, userChoiceOverridesAllFormats)
{
    UnitSettings unitSettings;
    unitSettings.set_outputUnitsByUser(customUnits());

    const auto expected = labels(customUnits());

    EXPECT_EQ(labels(unitSettings.getPQOutputUnits()), expected);
    EXPECT_EQ(labels(unitSettings.getAseOutputUnits()), expected);
    EXPECT_EQ(labels(unitSettings.getH5MDOutputUnits()), expected);
}

/**
 * @brief a later user choice replaces an earlier one
 */
TEST(TestUnitSettings, userChoiceCanBeChanged)
{
    UnitSettings unitSettings;
    unitSettings.set_outputUnitsByUser(customUnits());
    unitSettings.set_outputUnitsByUser(PQUnitDefaults);

    EXPECT_EQ(labels(unitSettings.getPQOutputUnits()), labels(PQUnitDefaults));
}
