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

#include "ringPolymerEngine.hpp"

#include <algorithm>
#include <cstddef>

#include "atom.hpp"
#include "engineOutput.hpp"
#include "frame.hpp"
#include "globalTimer.hpp"
#include "outputFileSettings.hpp"
#include "physicalData.hpp"
#include "timingsSettings.hpp"
#include "units/units.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

namespace engine
{

    /**
     * @brief resizes the vector of physical data for the ring polymer beads
     *
     * @param numberOfBeads
     */
    void RingPolymerEngine::resizeRingPolymerBeadPhysicalData(
        size_t numberOfBeads
    )
    {
        _ringPolymerBeadsPhysicalData.resize(numberOfBeads);
        _averageRingPolymerBeadsPhysicalData.resize(numberOfBeads);
    }

    /**
     * @brief writes the ring polymer output files using the default time step.
     *
     * @param outputSettings
     */
    void RingPolymerEngine::writeOutput(
        JobType /*jobType*/,
        const OutputFileSettings &outputSettings
    )
    {
        _writeOutput(
            outputSettings,
            getSettings().timings.get_timeStep(),
            getSettings().timings.get_startingStepCount()
        );
    }

    /**
     * @brief writes the ring polymer output files.
     *
     */
    void RingPolymerEngine::_writeOutput(
        const OutputFileSettings &outputSettings,
        const Time               &timeStep,
        size_t                    startingStepCount
    )
    {
        auto &averageRPMDData = _averageRingPolymerBeadsPhysicalData;
        auto &rpmdData        = _ringPolymerBeadsPhysicalData;

        const auto outputFreq = outputSettings.get_outputFrequency();
        const auto effStep    = getStep() + startingStepCount;

        if (0 == getStep() % outputFreq)
        {
#ifdef WITH_MPI
            if (mpi::MPI::isRoot())
#endif
            {
                const out::Frame frame{get_simulationBox(), getThermostat()};

                // the centroid text files exist only for plain xyz output
                if (outputSettings.get_trajFormat() == TrajectoryFormat::XYZ)
                {
                    getEngineOutput().writeXyzFile(frame, effStep);
                    getEngineOutput().writeVelFile(frame, effStep);
                    getEngineOutput().writeForceFile(frame, effStep);
                    getEngineOutput().writeChargeFile(frame, effStep);
                }
                getEngineOutput().writeRstFile(
                    frame,
                    effStep,
                    calculateTotalSimulationTime(
                        timeStep,
                        getSettings().timings.get_startingTime()
                    )
                );

                getEngineOutput().writeRingPolymerRstFile(_ringPolymerBeads);
                getEngineOutput().writeRingPolymerXyzFile(
                    _ringPolymerBeads,
                    effStep
                );
                getEngineOutput().writeRingPolymerVelFile(
                    _ringPolymerBeads,
                    effStep
                );
                getEngineOutput().writeRingPolymerForceFile(
                    _ringPolymerBeads,
                    effStep
                );
                getEngineOutput().writeRingPolymerChargeFile(
                    _ringPolymerBeads,
                    effStep
                );
            }
        }

        // NOTE:
        // stop and restart immediately time manager - maximum lost time is en
        // file writing in last step of simulation but on the other hand setup
        // is now included in total simulation time Unfortunately, setup is
        // therefore included in the first looptime output but this is not a big
        // problem - could also be a feature and not a bug
        timings::GlobalTimer::get().stopAndRestartSimulationTimer();
        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

        for (size_t i = 0; i < _ringPolymerBeads.size(); ++i)
        {
            rpmdData[i].set_loopTime(elapsedTime);
            averageRPMDData[i].updateAverages(rpmdData[i]);
        }

        if (0 == getStep() % outputFreq)
        {
            for (size_t i = 0; i < _ringPolymerBeads.size(); ++i)
                averageRPMDData[i].makeAverages(
                    static_cast<double>(outputFreq)
                );

            get_physicalData().copy(mean(rpmdData));
            get_averagePhysicalData() = mean(averageRPMDData);

            const auto simTime = calculateTotalSimulationTime(
                timeStep,
                getSettings().timings.get_startingTime()
            );

#ifdef WITH_MPI
            if (mpi::MPI::isRoot())
#endif
            {
                getEngineOutput().writeEnergyFile(
                    effStep,
                    get_averagePhysicalData(),
                    getSettings()
                );
                getEngineOutput().writeInstantEnergyFile(
                    effStep,
                    get_physicalData(),
                    getSettings()
                );
                getEngineOutput().writeMomentumFile(
                    effStep,
                    get_averagePhysicalData()
                );
                getEngineOutput().getInfoOutput().write(
                    simTime,
                    get_averagePhysicalData(),
                    getSettings()
                );

                getEngineOutput().writeRingPolymerEnergyFile(
                    startingStepCount + getStep(),
                    averageRPMDData
                );
            }

            for (size_t i = 0; i < _ringPolymerBeads.size(); ++i)
                averageRPMDData[i] = physicalData::PhysicalData();

            get_averagePhysicalData() = physicalData::PhysicalData();
        }

        for (size_t i = 0; i < _ringPolymerBeads.size(); ++i)
            rpmdData[i].reset();
    }

    /**
     * @brief coupling step of ring polymers
     *
     */
    void RingPolymerEngine::coupleRingPolymerBeads()
    {
        const auto nBeads = _ringPolymerBeads.size();
        const auto nAtoms = _ringPolymerBeads[0].getNumberOfAtoms();
        const auto temp =
            _getKinetics().getCurrentTargetTemperature().quantity_from_zero();

        // to silence narrowing conversion warning -- here not a problem
        const auto nBeads_ = static_cast<double>(nBeads);

        const auto rpmd_factor = nBeads_ * nBeads_ * kb * kb / reduced_planck /
                                 reduced_planck * temp * temp;

        for (size_t i = 0; i < nBeads; ++i)
        {
            auto &bead1 = _ringPolymerBeads[i];
            auto &bead2 = _ringPolymerBeads[(i + 1) % nBeads];

            for (size_t j = 0; j < nAtoms; ++j)
            {
                auto &atom1 = bead1.getAtom(j);
                auto &atom2 = bead2.getAtom(j);

                // the beads are wrapped into the box one by one
                const auto rawDelta = atom2.getPosition() - atom1.getPosition();
                const auto deltaPos =
                    rawDelta - bead1.getBox().calcShiftVector(rawDelta);

                const auto forceConstant = rpmd_factor * atom1.getMass();
                const auto force         = forceConstant * deltaPos;

                const auto energy = 0.5 * forceConstant * normSquared(deltaPos);

                _ringPolymerBeadsPhysicalData[i].addRingPolymerEnergy(energy);

                atom1.addForce(force);
                atom2.addForce(-force);
            }
        }
    }

    /**
     * @brief combining all beads into one simulation box
     *
     * @details coords, velocities and forces are averaged over all beads; the
     * coords as the images closest to the first bead, wrapped into the box
     *
     */
    void RingPolymerEngine::combineBeads()
    {
        const auto numberOfBeads = _ringPolymerBeads.size();

        std::ranges::for_each(
            get_simulationBox().getAtoms(),
            [](auto &atom)
            {
                atom->setPosition(Pos3D::zero());
                atom->setVelocity(Vel3D::zero());
                atom->setForce(Force3D::zero());
            }
        );

        auto addCoordinates = [this, numberOfBeads](auto &bead)
        {
            for (size_t i = 0; i < bead.getNumberOfAtoms(); ++i)
            {
                auto      &atom   = bead.getAtom(i);
                const auto nBeads = static_cast<double>(numberOfBeads);

                const auto first =
                    _ringPolymerBeads[0].getAtom(i).getPosition();
                const auto delta = atom.getPosition() - first;
                const auto image =
                    first + delta - bead.getBox().calcShiftVector(delta);

                const auto pos   = image / nBeads;
                const auto vel   = atom.getVelocity() / nBeads;
                const auto force = atom.getForce() / nBeads;

                get_simulationBox().getAtom(i).addPosition(pos);
                get_simulationBox().getAtom(i).addVelocity(vel);
                get_simulationBox().getAtom(i).addForce(force);
            }
        };

        std::ranges::for_each(_ringPolymerBeads, addCoordinates);

        for (auto &atom : get_simulationBox().getAtoms())
        {
            auto position = atom->getPosition();
            get_simulationBox().applyPBC(position);
            atom->setPosition(position);
        }
    }

}   // namespace engine
