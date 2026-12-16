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

#ifndef SETUP__MANOSTAT_SETUP_HPP
#define SETUP__MANOSTAT_SETUP_HPP

#include <mstd/types.hpp>
namespace engine
{
    class Engine;     // forward declaration
    class MDEngine;   // forward declaration
}   // namespace engine

class ManostatSettings;   // forward declaration

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

struct Settings;   // forward declaration
namespace setup
{
    void setupManostat(
        engine::Engine &,
        const Settings &,
        const molsys::SimulationBox &
    );

    /**
     * @class ManostatSetup
     *
     * @brief Setup manostat
     *
     */
    class ManostatSetup
    {
       private:
        engine::MDEngine                     &_engine;
        mstd::ConstRef<molsys::SimulationBox> _simulationBox;
        mstd::ConstRef<Settings>              _settings;

       public:
        explicit ManostatSetup(
            engine::MDEngine            &engine,
            const Settings              &settings,
            const molsys::SimulationBox &simulationBox
        );

        void setup();

        void validateIsotropyFixedAxisCombination() const;

        [[nodiscard]] engine::MDEngine &getEngine() const;

       protected:
        static void _writeManostatSelection(
            const ManostatSettings &manostatSettings
        );
        static void _writeBerendsenSetup(const ManostatSettings &settings);
        static void _writeIsotropy(const ManostatSettings &settings);

       private:
        void _writeSetupInfo() const;
    };

}   // namespace setup

#endif   // SETUP__MANOSTAT_SETUP_HPP
