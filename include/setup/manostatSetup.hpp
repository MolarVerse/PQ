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

namespace manostat
{
    class Manostat;   // forward declaration
}   // namespace manostat

namespace setup
{
    void setupManostat(
        const Settings &,
        const molsys::SimulationBox &,
        std::unique_ptr<manostat::Manostat> &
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
        mstd::ConstRef<molsys::SimulationBox> _simulationBox;
        mstd::ConstRef<Settings>              _settings;

       public:
        explicit ManostatSetup(
            const Settings              &settings,
            const molsys::SimulationBox &simulationBox
        );

        void setup(std::unique_ptr<manostat::Manostat> &manostat);

        void validateIsotropyFixedAxisCombination() const;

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
