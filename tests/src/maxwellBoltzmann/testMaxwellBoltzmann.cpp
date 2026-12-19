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

#include <cmath>
#include <cstddef>
#include <memory>
#include <mstd/types.hpp>
#include <mstd/utils.hpp>
#include <string>
#include <vector>

#include "atom.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "maxwellBoltzmann.hpp"
#include "simulationBox.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

namespace
{

    // Build a 3x3x3 block of 27 atoms with different masses on a slightly
    // distorted lattice (deterministic - no random numbers needed).
    molsys::SimulationBox *makeBox()
    {
        auto *box = new molsys::SimulationBox();

        const std::vector<Mass> masses{
            1.0 * g_per_mol,
            12.0 * g_per_mol,
            14.0 * g_per_mol,
            16.0 * g_per_mol
        };

        Mass totalMass = Mass::zero();
        for (size_t i = 0; i < 27; ++i)
        {
            const auto x      = static_cast<double>(i % 3);
            const auto y      = static_cast<double>((i / 3) % 3);
            const auto iDiv9  = i / 9;
            const auto z      = static_cast<double>(iDiv9);
            const auto scalar = 0.1 * std::sin(static_cast<double>(i));

            auto atom = std::make_shared<molsys::Atom>();
            atom->set_mass(masses[i % masses.size()]);
            atom->set_position(
                linalg::Vec3D(
                    (1.5 * x) + scalar,
                    (1.5 * y) - scalar,
                    (1.5 * z) + (0.5 * scalar)
                ) *
                angstrom
            );
            atom->set_velocity(linalg::Vec3D(0.0, 0.0, 0.0) * angstrom / s);

            totalMass += atom->get_mass();
            box->add_atoms(atom);
        }

        box->set_totalMass(totalMass);
        box->calculateDegreesOfFreedom();
        box->calculateCenterOfMass();

        return box;
    }

    // fixes the random seed for the lifetime of the guard
    struct SeedGuard
    {
        mstd::Ref<GeneralSettings> generalSettings;
        MSTD_NO_MOVE(SeedGuard);
        explicit SeedGuard(
            GeneralSettings &generalSettings,
            uint_fast32_t    seed
        );

        ~SeedGuard();

        MSTD_NO_COPY(SeedGuard);
    };

    SeedGuard::SeedGuard(GeneralSettings &generalSettings_, uint_fast32_t seed)
        : generalSettings(generalSettings_)
    {
        generalSettings->set_randomSeedByUser(seed);
    }

    SeedGuard::~SeedGuard() { *generalSettings = GeneralSettings{}; }

    std::vector<Vel3D> velocitiesOf(molsys::SimulationBox &simulationBox)
    {
        std::vector<Vel3D> velocities;
        for (const auto &atom : simulationBox.getAtomsNew())
            velocities.push_back(atom.get_velocity());
        return velocities;
    }

    // sum of |m v| - natural scale of the total linear momentum
    Momentum momentumScale(molsys::SimulationBox &simulationBox)
    {
        Momentum scale = Momentum::zero();
        for (const auto &atom : simulationBox.getAtomsNew())
            scale += atom.get_mass() * norm(atom.get_velocity());
        return scale;
    }

    // sum of |m (r - R)| |v| - natural scale of the total angular momentum
    AngularMomentum angularMomentumScale(molsys::SimulationBox &simulationBox)
    {
        simulationBox.calculateCenterOfMass();
        const auto centerOfMass = simulationBox.get_centerOfMass();

        AngularMomentum scale = AngularMomentum::zero();
        for (const auto &atom : simulationBox.getAtomsNew())
        {
            const auto relativePosition = atom.get_position() - centerOfMass;
            scale += atom.get_mass() * norm(relativePosition) *
                     norm(atom.get_velocity());
        }
        return scale;
    }

    AngularMomentum3D angularMomentumOf(molsys::SimulationBox &simulationBox)
    {
        simulationBox.calculateCenterOfMass();
        return simulationBox.calculateAngularMomentum(
            simulationBox.calculateMomentum()
        );
    }
}   // namespace

TEST(TestMaxwellBoltzmann, initializeVelocitiesRemovesLinearMomentum)
{
    auto           *box = makeBox();
    GeneralSettings generalSettings;
    maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
        .initializeVelocities(*box, toTemperature(300.0));

    const auto momentum = box->calculateMomentum();
    const auto scale    = momentumScale(*box);
    ASSERT_GT(scale, Momentum::zero());

    for (size_t i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(
            momentum[i].numerical_value_in(g_per_mol * angstrom / s),
            0.0,
            1e-10 * scale.numerical_value_in(g_per_mol * angstrom / s)
        );
    }

    delete box;
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesRemovesAngularMomentum)
{
    auto           *box = makeBox();
    GeneralSettings generalSettings;
    maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
        .initializeVelocities(*box, toTemperature(300.0));

    const auto angularMomentum = angularMomentumOf(*box);
    const auto scale           = angularMomentumScale(*box);
    ASSERT_GT(scale, AngularMomentum::zero());

    for (size_t i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(
            angularMomentum[i].numerical_value_in(
                g_per_mol * angstrom * angstrom / s
            ),
            0.0,
            1e-10 *
                scale.numerical_value_in(g_per_mol * angstrom * angstrom / s)
        );
    }

    delete box;
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesReachesTargetTemperature)
{
    for (const auto target : {10.0, 300.0, 5000.0})
    {
        SCOPED_TRACE("target temperature " + std::to_string(target));

        auto           *box = makeBox();
        GeneralSettings generalSettings;
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(target));

        // temperature is rescaled last and rescaling does not reintroduce
        // any linear or angular momentum
        EXPECT_NEAR(
            box->calculateTemperature().quantity_from_zero().numerical_value_in(
                K
            ),
            target,
            1e-9 * target
        );

        delete box;
    }
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesSatisfiesAllConstraintsTogether)
{
    // different random numbers must never break the ordering
    // momentum -> angular momentum -> temperature
    for (uint_fast32_t seed = 1; seed <= 25; ++seed)
    {
        SCOPED_TRACE("seed " + std::to_string(seed));
        GeneralSettings generalSettings;
        const SeedGuard guard(generalSettings, seed);

        auto *box = makeBox();
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(300.0));

        const auto momentum        = box->calculateMomentum();
        const auto angularMomentum = angularMomentumOf(*box);
        const auto pScale          = momentumScale(*box);
        const auto lScale          = angularMomentumScale(*box);

        for (size_t i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(
                momentum[i].numerical_value_in(g_per_mol * angstrom / s),
                0.0,
                1e-10 * pScale.numerical_value_in(g_per_mol * angstrom / s)
            );
            EXPECT_NEAR(
                angularMomentum[i].numerical_value_in(
                    g_per_mol * angstrom * angstrom / s
                ),
                0.0,
                1e-10 * lScale.numerical_value_in(
                            g_per_mol * angstrom * angstrom / s
                        )
            );
        }
        EXPECT_NEAR(
            box->calculateTemperature().quantity_from_zero().numerical_value_in(
                K
            ),
            300.0,
            1e-9 * 300.0
        );

        delete box;
    }
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesGivesFiniteNonZeroVelocities)
{
    auto           *box = makeBox();
    GeneralSettings generalSettings;
    maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
        .initializeVelocities(*box, toTemperature(300.0));

    for (const auto &atom : box->getAtomsNew())
    {
        const auto velocity = atom.get_velocity();
        EXPECT_GT(norm(velocity), 0.0 * angstrom / s);
        for (size_t i = 0; i < 3; ++i) EXPECT_TRUE(isfinite(velocity[i]));
    }

    delete box;
}

TEST(
    TestMaxwellBoltzmann,
    initializeVelocitiesLeavesPositionsAndMassesUntouched
)
{
    auto *reference = makeBox();
    auto *box       = makeBox();

    GeneralSettings generalSettings;
    maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
        .initializeVelocities(*box, toTemperature(300.0));

    ASSERT_EQ(box->getNumberOfAtoms(), reference->getNumberOfAtoms());
    for (size_t i = 0; i < box->getNumberOfAtoms(); ++i)
    {
        EXPECT_EQ(
            box->getAtomsNew()[static_cast<std::ptrdiff_t>(i)].get_position(),
            reference->getAtomsNew()[static_cast<std::ptrdiff_t>(i)].get_position()
        );
        EXPECT_EQ(
            box->getAtomsNew()[static_cast<std::ptrdiff_t>(i)].get_mass(),
            reference->getAtomsNew()[static_cast<std::ptrdiff_t>(i)].get_mass()
        );
    }
    EXPECT_EQ(box->get_totalMass(), reference->get_totalMass());

    delete reference;
    delete box;
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesIsReproducibleForFixedSeed)
{
    std::vector<Vel3D> first;
    std::vector<Vel3D> second;
    std::vector<Vel3D> other;

    GeneralSettings generalSettings;
    {
        const SeedGuard guard(generalSettings, 4711);
        auto           *box = makeBox();
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(300.0));
        first = velocitiesOf(*box);
        delete box;
    }
    {
        const SeedGuard guard(generalSettings, 4711);
        auto           *box = makeBox();
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(300.0));
        second = velocitiesOf(*box);
        delete box;
    }
    {
        const SeedGuard guard(generalSettings, 4712);
        auto           *box = makeBox();
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(300.0));
        other = velocitiesOf(*box);
        delete box;
    }

    EXPECT_EQ(first, second);
    EXPECT_NE(first, other);
}

TEST(TestMaxwellBoltzmann, initializeVelocitiesForZeroTargetTemperatureThrows)
{
    GeneralSettings generalSettings;
    auto           *box = makeBox();

    EXPECT_THROW_MSG(
        maxwellBoltzmann::MaxwellBoltzmann(generalSettings)
            .initializeVelocities(*box, toTemperature(0.0)),
        exc::UserInputException,
        "Cannot rescale a zero-temperature system. Initialize velocities first."
    );

    delete box;
}
