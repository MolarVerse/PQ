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

#ifndef SETUP__RING_POLYMER_SETUP_HPP
#define SETUP__RING_POLYMER_SETUP_HPP

#include <mstd/types.hpp>
namespace engine
{
    class Engine;              // forward declaration
    class RingPolymerEngine;   // forward declaration
}   // namespace engine

struct Settings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupRingPolymer(
        engine::Engine &,
        const Settings &,
        const molsys::SimulationBox &
    );

    /**
     * @class RingPolymerSetup
     *
     * @details class to setup a ring polymer simulation
     *
     */
    class RingPolymerSetup
    {
       private:
        engine::RingPolymerEngine            &_engine;
        mstd::ConstRef<Settings>              _settings;
        mstd::ConstRef<molsys::SimulationBox> _simulationBox;

       public:
        explicit RingPolymerSetup(
            engine::RingPolymerEngine   &engine,
            const Settings              &settings,
            const molsys::SimulationBox &simulationBox
        );

        void setup();
        void setupPhysicalData();
        void setupSimulationBox();
        void initializeBeads();
        void initializeVelocitiesOfBeads();
    };

}   // namespace setup

#endif   // SETUP__RING_POLYMER_SETUP_HPP
