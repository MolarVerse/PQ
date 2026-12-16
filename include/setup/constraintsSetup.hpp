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

#ifndef SETUP__CONSTRAINTS_SETUP_HPP
#define SETUP__CONSTRAINTS_SETUP_HPP

#include <cstddef>
#include <mstd/types.hpp>

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

struct Settings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupConstraints(
        const Settings &settings,
        engine::Engine &,
        molsys::SimulationBox &
    );

    /**
     * @class ConstraintsSetup
     *
     * @brief Setup constraints before reading guffdat file
     *
     */
    class ConstraintsSetup
    {
       private:
        engine::Engine                  &_engine;
        mstd::ConstRef<Settings>         _settings;
        mstd::Ref<molsys::SimulationBox> _simulationBox;

        size_t _shakeConstraints  = 0;
        size_t _mShakeConstraints = 0;

       public:
        explicit ConstraintsSetup(
            const Settings        &settings,
            engine::Engine        &engine,
            molsys::SimulationBox &simulationBox
        );

        void setup();

        void setupMShake();

        void setupRefBondLengths();
        void setupDegreesOfFreedom();

        void writeSetupInfo();
        void writeEnabled();
        void writeDof();
        void writeTolerance();
        void writeMaxIter();
        void writeNConstraintBonds();
    };

}   // namespace setup

#endif   // SETUP__CONSTRAINTS_SETUP_HPP
