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

#ifndef INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_READER_HPP
#define INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_READER_HPP

#include <mstd/types.hpp>
#include <string>

#include "input/common/beginEndReader.hpp"

struct Settings;

namespace out
{
    class LogOutput;
}   // namespace out

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace ff
{
    class ForceField;
}   // namespace ff

namespace constraints
{
    class Constraints;
}   // namespace constraints

namespace input::topology
{
    class TopologySection;
    struct TopologyProcessData;

    void readTopologyFile(
        const Settings           &settings,
        molsys::SimulationBox    &simulationBox,
        ff::ForceField           *forceField,
        constraints::Constraints *constraints,
        out::LogOutput           &logOutput
    );

    [[nodiscard]] bool isNeeded(const Settings &settings);

    /**
     * @class TopologyReader
     *
     * @brief reads topology file and sets settings
     *
     */
    class TopologyReader : public BeginEndReader<ExceptionType::TopologyError>
    {
       private:
        mstd::Ref<molsys::SimulationBox> _simBox;

       public:
        explicit TopologyReader(
            const std::string        &fileName,
            molsys::SimulationBox    &simulationBox,
            ff::ForceField           *forceField,
            constraints::Constraints *constraints
        );

        void read();
    };

}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_READER_HPP
