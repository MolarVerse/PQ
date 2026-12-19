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

namespace pot
{
    class NonCoulombPotential;   // forward declaration
    class Potential;             // forward declaration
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
        pot::Potential        &potential,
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
        mstd::ConstRef<Settings>         _settings;
        mstd::Ref<molsys::SimulationBox> _simulationBox;

       public:
        explicit PotentialSetup(
            const Settings        &settings,
            molsys::SimulationBox &simulationBox
        );

        static std::unique_ptr<pot::NonCoulombPotential> makeNonCoulombPotential(
            const ForceFieldSettings &settings
        );

        void setup(pot::Potential &potential);
        void setupCoulomb(pot::Potential &potential);
        void setupNonCoulomb(pot::Potential &potential);
        void setupNonCoulombicPairs(pot::Potential &potential);

        void writeSetupInfo() const;
        void writeCoulombInfo() const;
        void writeNonCoulombInfo() const;
    };

}   // namespace setup

#endif   // SETUP__POTENTIAL_SETUP_HPP
