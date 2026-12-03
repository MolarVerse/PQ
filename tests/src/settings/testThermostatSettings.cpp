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

#include "enums/thermostat.hpp"
#include "thermostatSettings.hpp"

TEST(ThermostatSettingsTest, SetThermostatTypeTest)
{
    ThermostatSettings thermostatSettings;
    thermostatSettings.set_thermostatTypeByUser(ThermostatType::BERENDSEN);
    EXPECT_EQ(
        thermostatSettings.get_thermostatType(),
        ThermostatType::BERENDSEN
    );
    EXPECT_EQ(
        ThermostatTypeMeta::toString(thermostatSettings.get_thermostatType()),
        "BERENDSEN"
    );

    thermostatSettings.set_thermostatTypeByUser(ThermostatType::NONE);
    EXPECT_EQ(thermostatSettings.get_thermostatType(), ThermostatType::NONE);
    EXPECT_EQ(
        ThermostatTypeMeta::toString(thermostatSettings.get_thermostatType()),
        "NONE"
    );

    thermostatSettings.set_thermostatTypeByUser(ThermostatType::LANGEVIN);
    EXPECT_EQ(
        thermostatSettings.get_thermostatType(),
        ThermostatType::LANGEVIN
    );
    EXPECT_EQ(
        ThermostatTypeMeta::toString(thermostatSettings.get_thermostatType()),
        "LANGEVIN"
    );

    thermostatSettings.set_thermostatTypeByUser(ThermostatType::NOSE_HOOVER);
    EXPECT_EQ(
        thermostatSettings.get_thermostatType(),
        ThermostatType::NOSE_HOOVER
    );
    EXPECT_EQ(
        ThermostatTypeMeta::toString(thermostatSettings.get_thermostatType()),
        "NOSE_HOOVER"
    );

    thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::VELOCITY_RESCALING
    );
    EXPECT_EQ(
        thermostatSettings.get_thermostatType(),
        ThermostatType::VELOCITY_RESCALING
    );
    EXPECT_EQ(
        ThermostatTypeMeta::toString(thermostatSettings.get_thermostatType()),
        "VELOCITY_RESCALING"
    );
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return ::RUN_ALL_TESTS();
}
