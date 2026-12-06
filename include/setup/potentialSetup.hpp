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

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace pot
{
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

class ForceFieldSettings;   // forward declaration

namespace setup
{
    void setupPotential(engine::Engine &);

    /**
     * @class PotentialSetup
     *
     * @brief Setup potential
     *
     */
    class PotentialSetup
    {
       private:
        engine::Engine &_engine;

       public:
        explicit PotentialSetup(engine::Engine &engine);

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
