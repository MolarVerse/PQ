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

#include "ringPolymerqmmdEngine.hpp"

#include <algorithm>

#include "integrator.hpp"
#include "manostat.hpp"
#include "thermostat.hpp"
#include "virial.hpp"

#ifdef WITH_MPI
#include <mpi.h>

#include "mpi.hpp"
#endif

namespace engine
{

    /**
     * @brief Takes one step in a ring polymer QM MD simulation.
     *
     * @details The step is taken in the following order:
     * - First step of the integrator
     * - Apply thermostat half step
     * - Run QM calculations
     * - Apply the molecular virial correction of each bead
     * - couple ring polymer beads
     * - Apply thermostat on forces
     * - Second step of the integrator
     * - Apply thermostat
     * - Calculate kinetic energy and momentum
     * - Apply manostat
     * - Reset temperature and momentum
     *
     */
    void RingPolymerQMMDEngine::takeStep()
    {
        applyThermostatHalfStep();

        const auto &timeStep = getSettings().timings.get_timeStep();

        std::ranges::for_each(
            getRingPolymerBeads(),
            [this, &timeStep](auto &bead)
            { getIntegrator().firstStep(bead, timeStep); }
        );

        qmCalculation();
        applyMolecularVirialCorrection();

        get_constraints().applyDistanceConstraints(
            get_simulationBox(),
            get_physicalData(),
            calculateTotalSimulationTime(
                timeStep,
                getSettings().timings.get_startingTime()
            )
        );

        coupleRingPolymerBeads();

        std::ranges::for_each(
            getRingPolymerBeads(),
            [this, &timeStep](auto &bead)
            {
                getThermostat().applyThermostatOnForces(
                    bead,
                    _getKinetics().getCurrentTargetTemperature()
                );

                getIntegrator().secondStep(bead, timeStep);
            }
        );

        applyThermostat();

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &bead = getRingPolymerBeads()[i];
            getRingPolymerBeadsPhysicalData()[i].calculateKinetics(bead);
        }

        applyManostat();

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &data = getRingPolymerBeadsPhysicalData()[i];
            auto &bead = getRingPolymerBeads()[i];

            getResetKinetics().reset(
                getStep(),
                data,
                bead,
                _getKinetics().getCurrentTargetTemperature()
            );
        }

        combineBeads();

        _getKinetics().applyTemperatureRamping();
    }

    /**
     * @brief apply the intramolecular virial correction to each bead
     *
     * @details The bead counterpart of the correction in MDEngine::takeStep.
     * It does nothing for virial = atomic.
     */
    void RingPolymerQMMDEngine::applyMolecularVirialCorrection()
    {
        const auto &manostatSettings = getSettings().manostatSettings;

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            getRingPolymerBeadsPhysicalData()[i].addVirial(
                virial::intraMolecularVirialCorrection(
                    getRingPolymerBeads()[i],
                    manostatSettings
                )
            );
        }
    }

/**
 * @brief qm calculation
 *
 * @details if mpi is activated, each process runs the qm calculation for a
 * single bead or (portion of beads)
 *
 */
#ifdef WITH_MPI
    void RingPolymerQMMDEngine::qmCalculation()
    {
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            if (i % mpi::MPI::getSize() == mpi::MPI::getRank())
            {
                auto &bead = getRingPolymerBeads()[i];
                auto &data = getRingPolymerBeadsPhysicalData()[i];

                getQMRunner()->run(
                    bead,
                    data,
                    getSettings().fileSettings,
                    getSettings().hybridSettings
                );
            }
        }

        ::MPI_Barrier(MPI_COMM_WORLD);

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto forces   = getRingPolymerBeads()[i].flattenForces();
            auto qmEnergy = getRingPolymerBeadsPhysicalData()[i].get_qmEnergy();

            auto virial =
                getRingPolymerBeadsPhysicalData()[i].get_virial().toStdVector();

            ::MPI_Bcast(
                forces.data(),
                forces.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );

            ::MPI_Bcast(
                &qmEnergy,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                virial.data(),
                virial.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );

            getRingPolymerBeads()[i].deFlattenForces(forces);
            getRingPolymerBeadsPhysicalData()[i].set_qmEnergy(qmEnergy);
            getRingPolymerBeadsPhysicalData()[i].set_virial(
                linalg::StaticMatrix3x3(virial)
            );
        }
    }
#else
    void RingPolymerQMMDEngine::qmCalculation()
    {
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            getQMRunner()->run(
                getRingPolymerBeads()[i],
                getRingPolymerBeadsPhysicalData()[i],
                getSettings().fileSettings,
                getSettings().hybridSettings
            );
        }
    }
#endif

/**
 * @brief apply thermostat for half step
 *
 * @details if mpi is activated, each process runs the thermostat for a single
 * bead or (portion of beads)
 *
 */
#ifdef WITH_MPI
    void RingPolymerQMMDEngine::applyThermostatHalfStep()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            if (i % mpi::MPI::getSize() == mpi::MPI::getRank())
            {
                auto &bead = getRingPolymerBeads()[i];
                auto &data = getRingPolymerBeadsPhysicalData()[i];

                getThermostat().applyThermostatHalfStep(
                    bead,
                    data,
                    _getKinetics().getCurrentTargetTemperature(),
                    timeStep
                );
            }
        }

        ::MPI_Barrier(MPI_COMM_WORLD);

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto velocities = getRingPolymerBeads()[i].flattenVelocities();

            ::MPI_Bcast(
                velocities.data(),
                velocities.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );

            getRingPolymerBeads()[i].deFlattenVelocities(velocities);
        }
    }
#else
    void RingPolymerQMMDEngine::applyThermostatHalfStep()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &bead = getRingPolymerBeads()[i];
            auto &data = getRingPolymerBeadsPhysicalData()[i];

            getThermostat().applyThermostatHalfStep(
                bead,
                data,
                _getKinetics().getCurrentTargetTemperature(),
                timeStep
            );
        }
    }
#endif

/**
 * @brief apply thermostat
 *
 * @details if mpi is activated, each process runs the thermostat for a single
 * bead or (portion of beads)
 *
 */
#ifdef WITH_MPI
    void RingPolymerQMMDEngine::applyThermostat()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            if (i % mpi::MPI::getSize() == mpi::MPI::getRank())
            {
                auto &bead = getRingPolymerBeads()[i];
                auto &data = getRingPolymerBeadsPhysicalData()[i];

                getThermostat().applyThermostat(
                    bead,
                    data,
                    _getKinetics().getCurrentTargetTemperature(),
                    timeStep
                );
            }
        }

        ::MPI_Barrier(MPI_COMM_WORLD);

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &data = getRingPolymerBeadsPhysicalData()[i];

            auto velocities  = getRingPolymerBeads()[i].flattenVelocities();
            auto temperature = data.get_temperature();

            auto noseHooverMomentumEnergy = data.get_noseHooverMomentumEnergy();
            auto noseHooverFrictionEnergy = data.get_noseHooverFrictionEnergy();

            ::MPI_Bcast(
                velocities.data(),
                velocities.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                &temperature,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                &noseHooverMomentumEnergy,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                &noseHooverFrictionEnergy,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );

            getRingPolymerBeads()[i].deFlattenVelocities(velocities);
            data.set_temperature(temperature);
            data.set_noseHooverMomentumEnergy(noseHooverMomentumEnergy);
            data.set_noseHooverFrictionEnergy(noseHooverFrictionEnergy);
        }
    }
#else
    void RingPolymerQMMDEngine::applyThermostat()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &bead = getRingPolymerBeads()[i];
            auto &data = getRingPolymerBeadsPhysicalData()[i];

            getThermostat().applyThermostat(
                bead,
                data,
                _getKinetics().getCurrentTargetTemperature(),
                timeStep
            );
        }
    }
#endif

/**
 * @brief apply manostat
 *
 * @details if mpi is activated, each process runs the manostat for a single
 * bead or (portion of beads)
 *
 */
#ifdef WITH_MPI
    void RingPolymerQMMDEngine::applyManostat()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            if (i % mpi::MPI::getSize() == mpi::MPI::getRank())
            {
                auto &bead = getRingPolymerBeads()[i];
                auto &data = getRingPolymerBeadsPhysicalData()[i];

                getManostat().applyManostat(
                    bead,
                    data,
                    _getKinetics().getCurrentTargetTemperature(),
                    timeStep,
                    getSettings().potentialSettings.get_coulombRadiusCutoff()
                );
            }
        }

        ::MPI_Barrier(MPI_COMM_WORLD);

        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            const auto bead       = getRingPolymerBeads()[i];
            auto       positions  = bead.flattenPositions();
            auto       velocities = bead.flattenVelocities();

            auto &box = *bead.get_box();

            const auto oldBoxDimensions = box.get_boxDimensions();
            auto       boxDimensions    = oldBoxDimensions.toStdVector();
            auto volume  = getRingPolymerBeadsPhysicalData()[i].get_volume();
            auto density = getRingPolymerBeadsPhysicalData()[i].get_density();

            ::MPI_Bcast(
                velocities.data(),
                velocities.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                positions.data(),
                positions.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                boxDimensions.data(),
                boxDimensions.size(),
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                &volume,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );
            ::MPI_Bcast(
                &density,
                1,
                MPI_DOUBLE,
                i % mpi::MPI::getSize(),
                MPI_COMM_WORLD
            );

            const auto boxDimensionsVec =
                Pos3D(boxDimensions[0], boxDimensions[1], boxDimensions[2]);

            getRingPolymerBeads()[i].deFlattenVelocities(velocities);
            getRingPolymerBeads()[i].deFlattenPositions(positions);

            const auto scalingTensor =
                linalg::diagonalMatrix(boxDimensionsVec / oldBoxDimensions);
            box.scaleBox(scalingTensor);

            getRingPolymerBeadsPhysicalData()[i].set_volume(volume);
            getRingPolymerBeadsPhysicalData()[i].set_density(density);
        }
    }
#else
    void RingPolymerQMMDEngine::applyManostat()
    {
        const auto &timeStep = getSettings().timings.get_timeStep();
        for (size_t i = 0; i < getRingPolymerBeads().size(); ++i)
        {
            auto &bead = getRingPolymerBeads()[i];
            auto &data = getRingPolymerBeadsPhysicalData()[i];

            getManostat().applyManostat(
                bead,
                data,
                _getKinetics().getCurrentTargetTemperature(),
                timeStep,
                getSettings().potentialSettings.get_coulombRadiusCutoff()
            );
        }
    }
#endif

}   // namespace engine
