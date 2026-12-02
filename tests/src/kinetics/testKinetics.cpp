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

#include "exceptions.hpp"
#include "kinetics.hpp"
#include "thermostatSettings.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    KineticsSettings rampSettings(
        double start,
        double end,
        size_t steps,
        size_t frequency
    )
    {
        KineticsSettings settings;
        settings.set_startTemperatureByUser(toTemperature(start));
        settings.set_endTemperatureByUser(toTemperature(end));
        settings.set_temperatureRampStepsByUser(steps);
        settings.set_temperatureRampFrequencyByUser(frequency);
        settings.finalize(1000);
        return settings;
    }

    void expectTemperature(const kinetics::Kinetics &kin, double kelvin)
    {
        EXPECT_DOUBLE_EQ(
            kin.getCurrentTargetTemperature()
                .quantity_from_zero()
                .numerical_value_in(K),
            kelvin
        );
    }
}   // namespace

TEST(TestKinetics, noRampKeepsTargetTemperature)
{
    KineticsSettings settings;
    settings.set_targetTemperatureByUser(toTemperature(300.0));
    settings.finalize(1000);

    kinetics::Kinetics kin{settings};
    expectTemperature(kin, 300.0);

    kin.applyTemperatureRamping();
    expectTemperature(kin, 300.0);
}

TEST(TestKinetics, startsAtStartTemperature)
{
    const auto settings = rampSettings(300.0, 302.0, 2, 1);

    kinetics::Kinetics kin{settings};
    expectTemperature(kin, 300.0);
}

TEST(TestKinetics, rampEveryStepReachesEndTemperatureAndStops)
{
    const auto         settings = rampSettings(300.0, 302.0, 2, 1);
    kinetics::Kinetics kin{settings};

    kin.applyTemperatureRamping();
    expectTemperature(kin, 301.0);

    kin.applyTemperatureRamping();
    expectTemperature(kin, 302.0);

    // ramp is finished, the temperature must stay constant
    kin.applyTemperatureRamping();
    expectTemperature(kin, 302.0);
}

TEST(TestKinetics, rampWithFrequencyUpdatesEveryNthStep)
{
    const auto         settings = rampSettings(300.0, 302.0, 4, 2);
    kinetics::Kinetics kin{settings};

    kin.applyTemperatureRamping();
    expectTemperature(kin, 300.0);
    kin.applyTemperatureRamping();
    expectTemperature(kin, 301.0);
    kin.applyTemperatureRamping();
    expectTemperature(kin, 301.0);
    kin.applyTemperatureRamping();
    expectTemperature(kin, 302.0);
    kin.applyTemperatureRamping();
    expectTemperature(kin, 302.0);
}

TEST(TestKinetics, onlyEndTemperatureDefinedIsUsedFromStart)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_endTemperatureByUser(toTemperature(300.0));
    kineticsSettings.finalize(1000);

    kinetics::Kinetics kin{kineticsSettings};
    expectTemperature(kin, 300.0);
}

TEST(TestKinetics, finalizeComputesIncreaseAndStepsForFullSimulation)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_targetTemperatureByUser(toTemperature(300.0));
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));
    kineticsSettings.finalize(100);

    EXPECT_EQ(
        kineticsSettings.get_temperatureIncrease(),
        mstd::units::delta<K>(1.0)
    );
    EXPECT_EQ(kineticsSettings.get_temperatureRampSteps(), 100);
}

TEST(TestKinetics, finalizeComputesIncreaseForExplicitSteps)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_targetTemperatureByUser(toTemperature(300.0));
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));
    kineticsSettings.set_temperatureRampStepsByUser(50);
    kineticsSettings.finalize(100);

    EXPECT_EQ(
        kineticsSettings.get_temperatureIncrease(),
        mstd::units::delta<K>(2.0)
    );
    EXPECT_EQ(kineticsSettings.get_temperatureRampSteps(), 50);
}

TEST(TestKinetics, finalizeComputesIncreaseWithRampingFrequency)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_targetTemperatureByUser(toTemperature(300.0));
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));
    kineticsSettings.set_temperatureRampFrequencyByUser(2);
    kineticsSettings.finalize(100);

    EXPECT_EQ(
        kineticsSettings.get_temperatureIncrease(),
        mstd::units::delta<K>(2.0)
    );
    EXPECT_EQ(kineticsSettings.get_temperatureRampSteps(), 100);
    EXPECT_EQ(kineticsSettings.get_temperatureRampFrequency(), 2);
}

TEST(TestKinetics, rampReachesEndWithPartialFinalInterval)
{
    const auto kineticsSettings = rampSettings(200.0, 300.0, 10, 3);

    // ceil(10 / 3) = 4 updates
    EXPECT_EQ(
        kineticsSettings.get_temperatureIncrease(),
        mstd::units::delta<K>(25.0)
    );

    kinetics::Kinetics kin{kineticsSettings};
    for (size_t step = 0; step < 10; ++step) kin.applyTemperatureRamping();

    expectTemperature(kin, 300.0);
}

TEST(TestKinetics, rejectsEmptyTemperatureRamp)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_targetTemperatureByUser(toTemperature(300.0));
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));

    EXPECT_THROW_MSG(
        kineticsSettings.finalize(0),
        exc::InputFileException,
        "Temperature ramp requires at least one simulation step"
    );
}

TEST(TestKinetics, rejectsZeroTemperatureRampFrequency)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_targetTemperatureByUser(toTemperature(300.0));
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));
    kineticsSettings.set_temperatureRampStepsByUser(10);
    kineticsSettings.set_temperatureRampFrequencyByUser(0);

    EXPECT_THROW_MSG(
        kineticsSettings.finalize(10),
        exc::InputFileException,
        "Temperature ramp frequency must be greater than zero"
    );
}

TEST(TestKinetics, rejectsStartTemperatureWithoutEndTemperature)
{
    KineticsSettings kineticsSettings;
    kineticsSettings.set_startTemperatureByUser(toTemperature(200.0));

    EXPECT_THROW_MSG(
        kineticsSettings.finalize(1000),
        exc::InputFileException,
        "A start temperature requires an end temperature or a target "
        "temperature to be defined"
    );
}
