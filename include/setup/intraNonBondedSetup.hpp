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

#ifndef SETUP__INTRA_NON_BONDED_SETUP_HPP
#define SETUP__INTRA_NON_BONDED_SETUP_HPP

#include <mstd/types.hpp>
namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

struct Settings;

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupIntraNonBonded(
        engine::Engine &,
        const Settings &,
        molsys::SimulationBox &
    );

    /**
     * @class IntraNonBondedSetup
     *
     * @brief Setup intra non bonded interactions
     *
     */
    class IntraNonBondedSetup
    {
       private:
        engine::Engine                  &_engine;
        mstd::ConstRef<Settings>         _settings;
        mstd::Ref<molsys::SimulationBox> _simulationBox;

       public:
        explicit IntraNonBondedSetup(
            engine::Engine        &engine,
            const Settings        &settings,
            molsys::SimulationBox &simulationBox
        );

        void setup();
    };

}   // namespace setup

#endif   // SETUP__INTRA_NON_BONDED_SETUP_HPP
