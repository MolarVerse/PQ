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

#ifndef INPUT__RESTART_FILE_READER__RESTART_FILE_READER_HPP
#define INPUT__RESTART_FILE_READER__RESTART_FILE_READER_HPP

#include <fstream>
#include <memory>
#include <mstd/types.hpp>
#include <string>
#include <vector>

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

struct Settings;         // forward declaration
class GeneralSettings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

namespace input::restartFile
{
    class RestartFileSection;   // forward declaration

    void readRestartFile(
        Settings              &settings,
        molsys::SimulationBox &simulationBox,
        out::LogOutput        &logOutput
    );

    /**
     * @class RestartFileReader
     *
     * @brief Reads a .rst file and sets the simulation box in the engine
     *
     */
    class RestartFileReader
    {
       private:
        const std::string _fileName;
        std::ifstream     _fp;

        std::unique_ptr<RestartFileSection>              _atomSection;
        std::vector<std::unique_ptr<RestartFileSection>> _sections;

       public:
        explicit RestartFileReader(const std::string &fileName);

        void read(
            Settings              &settings,
            molsys::SimulationBox &simulationBox,
            out::LogOutput        &logOutput
        );
        RestartFileSection *determineSection(
            std::vector<std::string> &lineElements
        );

       private:
        void _finalize(
            Settings                    &settings,
            const molsys::SimulationBox &simulationBox,
            out::LogOutput              &logOutput
        ) const;
        void _integrityCheck(
            Settings                    &settings,
            const molsys::SimulationBox &simulationBox,
            out::LogOutput              &logOutput
        ) const;
        static void _writeInfo(
            const Settings &settings,
            out::LogOutput &logOutput
        );
    };

}   // namespace input::restartFile

#endif   // INPUT__RESTART_FILE_READER__RESTART_FILE_READER_HPP
