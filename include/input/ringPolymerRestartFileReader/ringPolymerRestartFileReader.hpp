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

#ifndef INPUT__RING_POLYMER_RESTART_FILE_READER__RING_POLYMER_RESTART_FILE_READER_HPP
#define INPUT__RING_POLYMER_RESTART_FILE_READER__RING_POLYMER_RESTART_FILE_READER_HPP

#include <fstream>
#include <mstd/types.hpp>
#include <string>

struct Settings;

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace input::ringPolymer
{
    void readRingPolymerRestartFile(
        const Settings                     &settings,
        std::vector<molsys::SimulationBox> &beads
    );

    /**
     * @class RingPolymerRestartFileReader
     *
     * @brief Reads a .rpmd.rst file sets the ring polymer beads in the engine
     *
     */
    class RingPolymerRestartFileReader
    {
       private:
        const std::string        _fileName;
        std::ifstream            _fp;
        mstd::ConstRef<Settings> _settings;

       public:
        RingPolymerRestartFileReader(
            const std::string &,
            const Settings &settings
        );

        void read(std::vector<molsys::SimulationBox> &beads);
    };
}   // namespace input::ringPolymer

#endif   // INPUT__RING_POLYMER_RESTART_FILE_READER__RING_POLYMER_RESTART_FILE_READER_HPP
