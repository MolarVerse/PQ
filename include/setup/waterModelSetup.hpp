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

namespace ff
{
    class ForceField;   // forward declaration
}   // namespace ff

namespace constraints
{
    class Constraints;   // forward declaration
}   // namespace constraints

namespace waterModel
{
    class IntraWater;   // forward declaration
    class InterWater;   // forward declaration
}   // namespace waterModel

namespace setup
{

    void setupWaterModel(
        const Settings                          &settings,
        molsys::SimulationBox                   &simulationBox,
        const ff::ForceField                    &forceField,
        constraints::Constraints                &constraints,
        std::unique_ptr<waterModel::IntraWater> &intraWater,
        std::unique_ptr<waterModel::InterWater> &interWater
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
        mstd::ConstRef<Settings>            _settings;
        mstd::Ref<molsys::SimulationBox>    _simulationBox;
        mstd::ConstRef<ff::ForceField>      _forceField;
        mstd::Ref<constraints::Constraints> _constraints;

       public:
        explicit WaterModelSetup(
            const Settings           &settings,
            molsys::SimulationBox    &simulationBox,
            const ff::ForceField     &forceField,
            constraints::Constraints &constraints
        );

        void setup(
            std::unique_ptr<waterModel::IntraWater> &intraWater,
            std::unique_ptr<waterModel::InterWater> &interWater
        );

       private:
        void _makeInterWater(
            std::unique_ptr<waterModel::InterWater> &interWater
        );
        void _makeIntraWater(
            std::unique_ptr<waterModel::IntraWater> &intraWater
        );
        void _checkTopologyFile();
        void _checkMoldescriptorWaterCharge(
            const waterModel::InterWaterState &
        );
        void _shakeSetupForRigidWater(const RigidWaterGeometry &geometry);
    };

}   // namespace setup

#endif   // SETUP__WATER_MODEL_SETUP_HPP
