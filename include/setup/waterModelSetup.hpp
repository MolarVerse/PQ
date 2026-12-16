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

#ifndef SETUP__WATER_MODEL_SETUP_HPP
#define SETUP__WATER_MODEL_SETUP_HPP

#include <mstd/types.hpp>

namespace engine
{
    class MDEngine;   // forward declaration
    class Engine;     // forward declaration
}   // namespace engine

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace waterModel
{
    struct InterWaterState;   // forward declaration
}   // namespace waterModel

struct Settings;             // forward declaration
struct RigidWaterGeometry;   // forward declaration

namespace setup
{

    void setupWaterModel(
        const Settings &settings,
        engine::Engine &,
        molsys::SimulationBox &
    );

    /**
     * @class WaterModelSetup
     *
     * @brief this class setups up the water model for the simulation
     *
     */
    class WaterModelSetup
    {
       private:
        engine::Engine                  &_engine;
        mstd::Ref<molsys::SimulationBox> _simulationBox;
        mstd::ConstRef<Settings>         _settings;

       public:
        explicit WaterModelSetup(
            const Settings        &settings,
            engine::MDEngine      &engine,
            molsys::SimulationBox &simulationBox
        );

        void setup();

       private:
        void _makeInterWater();
        void _makeIntraWater();
        void _checkTopologyFile();
        void _checkMoldescriptorWaterCharge(
            const waterModel::InterWaterState &
        );
        void _shakeSetupForRigidWater(const RigidWaterGeometry &geometry);
    };

}   // namespace setup

#endif   // SETUP__WATER_MODEL_SETUP_HPP
