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

#ifndef SETUP__POTENTIAL_SETUP_HPP
#define SETUP__POTENTIAL_SETUP_HPP

#include <memory>
#include <mstd/types.hpp>

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace pot
{
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

struct Settings;
class ForceFieldSettings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupPotential(
        const Settings        &settings,
        engine::Engine        &engine,
        molsys::SimulationBox &simulationBox
    );

    /**
     * @class PotentialSetup
     *
     * @brief Setup potential
     *
     */
    class PotentialSetup
    {
       private:
        engine::Engine                  &_engine;
        mstd::ConstRef<Settings>         _settings;
        mstd::Ref<molsys::SimulationBox> _simulationBox;

       public:
        explicit PotentialSetup(
            engine::Engine        &engine,
            const Settings        &settings,
            molsys::SimulationBox &simulationBox
        );

        static std::unique_ptr<pot::NonCoulombPotential> makeNonCoulombPotential(
            const ForceFieldSettings &settings
        );

        void setup();
        void setupCoulomb();
        void setupNonCoulomb();
        void setupNonCoulombicPairs();

        void writeSetupInfo() const;
        void writeCoulombInfo() const;
        void writeNonCoulombInfo() const;
    };

}   // namespace setup

#endif   // SETUP__POTENTIAL_SETUP_HPP
