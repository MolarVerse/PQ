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

#ifndef ENGINE__RING_POLYMER_ENGINE_HPP
#define ENGINE__RING_POLYMER_ENGINE_HPP

#include <vector>

#include "enums/jobType.hpp"
#include "mdEngine.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"

class OutputFileSettings;
class TestRingPolymerEngineOutputGating;

namespace engine
{
    /**
     * @class RingPolymerEngine
     *
     * @details Contains all the information needed to run a ring polymer
     * simulation
     *
     */
    class RingPolymerEngine : virtual public MDEngine
    {
       private:
        std::vector<molsys::SimulationBox>      _ringPolymerBeads;
        std::vector<physicalData::PhysicalData> _ringPolymerBeadsPhysicalData;
        std::vector<physicalData::PhysicalData>
            _averageRingPolymerBeadsPhysicalData;

       public:
        RingPolymerEngine(
            const Settings &settings,
            EngineData     &engineData,
            MDEngineData   &mdEngineData
        );

        void writeOutput(
            JobType /*jobType*/,
            const OutputFileSettings &outputSettings
        ) override;

        void resizeRingPolymerBeadPhysicalData(size_t numberOfBeads);

        void coupleRingPolymerBeads();
        void combineBeads();

        /************************
         * standard add methods *
         ************************/

        void addRingPolymerBead(const molsys::SimulationBox &simulationBox);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] std::vector<molsys::SimulationBox> &getRingPolymerBeads();

        [[nodiscard]] std::vector<physicalData::PhysicalData> &getRingPolymerBeadsPhysicalData(
        );

       private:
        void _writeOutput(
            const OutputFileSettings &outputSettings,
            const Time               &timeStep,
            size_t                    startingStepCount
        );

        friend class ::TestRingPolymerEngineOutputGating;
    };

    inline void RingPolymerEngine::addRingPolymerBead(
        const molsys::SimulationBox &simulationBox
    )
    {
        _ringPolymerBeads.push_back(simulationBox);
    }

    inline std::vector<molsys::SimulationBox> &RingPolymerEngine::
        getRingPolymerBeads()
    {
        return _ringPolymerBeads;
    }

    inline std::vector<physicalData::PhysicalData> &RingPolymerEngine::
        getRingPolymerBeadsPhysicalData()
    {
        return _ringPolymerBeadsPhysicalData;
    }
}   // namespace engine

#endif   // ENGINE__RING_POLYMER_ENGINE_HPP
