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

#include "ringPolymerSetup.hpp"

#include <algorithm>
#include <cstddef>

#include "fileSettings.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "maxwellBoltzmann.hpp"
#include "ringPolymerEngine.hpp"
#include "ringPolymerRestartFileReader.hpp"
#include "ringPolymerSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

namespace setup
{

    /**
     * @brief wrapper to build RingPolymerSetup object and call setup
     *
     * @param engine
     */
    void setupRingPolymer(
        engine::Engine              &engine,
        const Settings              &settings,
        const molsys::SimulationBox &simulationBox
    )
    {
        if (!isRingPolymerMDActivated(settings.generalSettings.get_jobType()))
        {
#ifdef WITH_MPI
            if (mpi::MPI::getSize() > 1)
                throw exc::MPIException(
                    "MPI parallelization with more than one process is not "
                    "supported for non-ring polymer MD"
                );
#endif

            return;
        }

        out::LogOutput::get().writeSetup("Ring Polymer MD (RPMD)", true);

        RingPolymerSetup ringPolySetup(
            dynamic_cast<engine::RingPolymerEngine &>(engine),
            settings,
            simulationBox
        );
        ringPolySetup.setup();
    }

    /**
     * @brief Construct a new Ring Polymer Setup object
     *
     * @param engine
     */
    RingPolymerSetup::RingPolymerSetup(
        engine::RingPolymerEngine   &engine,
        const Settings              &settings,
        const molsys::SimulationBox &simulationBox
    )
        : _engine(engine), _settings(settings), _simulationBox(simulationBox)
    {
    }

    /**
     * @brief setup a ring polymer simulation
     *
     */
    void RingPolymerSetup::setup()
    {
        setupPhysicalData();

        setupSimulationBox();

        initializeBeads();
    }

    /**
     * @brief setup physical data for ring polymer simulation
     *
     */
    void RingPolymerSetup::setupPhysicalData()
    {
        const auto nBeads = _settings->ringPolymerSettings.get_numberOfBeads();
        _engine.resizeRingPolymerBeadPhysicalData(nBeads);
    }

    /**
     * @brief setup simulation box for ring polymer simulation
     *
     */
    void RingPolymerSetup::setupSimulationBox()
    {
        const auto nBeads = _settings->ringPolymerSettings.get_numberOfBeads();

        for (size_t i = 0; i < nBeads; ++i)
        {
            molsys::SimulationBox bead;
            bead.copy(_simulationBox);

            _engine.addRingPolymerBead(bead);
        }
    }

    /**
     * @brief initialize beads for ring polymer simulation
     *
     * @details if no restart file is given, the velocities of the beads are
     * initialized with maxwell boltzmann distribution
     *
     */
    void RingPolymerSetup::initializeBeads()
    {
        const auto &fileSettings = _settings->fileSettings;

        if (fileSettings.isRingPolymerStartFileNameSetByUser())
        {
            auto             &log  = out::LogOutput::get();
            const auto *const msg  = "Reading ring polymer restart file: ";
            const auto       &file = fileSettings.get_rpmdStartFile();

            log.writeRead(msg, file, true);

            input::ringPolymer::readRingPolymerRestartFile(
                _settings,
                _engine.getRingPolymerBeads()
            );
        }
        else
        {
            initializeVelocitiesOfBeads();
        }
    }

    /**
     * @brief initialize velocities of beads with maxwell boltzmann distribution
     *
     */
    void RingPolymerSetup::initializeVelocitiesOfBeads()
    {
        // one generator for all beads: a generator per bead would be seeded
        // with the same user seed and give every bead the same velocities
        maxwellBoltzmann::MaxwellBoltzmann maxwellBoltzmann{
            _settings->generalSettings
        };

        const auto &startTemperature =
            _settings->kinetics.get_startTemperature();

        auto initVelocities = [&maxwellBoltzmann, &startTemperature](auto &bead)
        { maxwellBoltzmann.initializeVelocities(bead, startTemperature); };

        std::ranges::for_each(_engine.getRingPolymerBeads(), initVelocities);
    }

}   // namespace setup
