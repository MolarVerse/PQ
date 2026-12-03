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

#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct Settings;

namespace out
{
    class LogOutput;
}   // namespace out

namespace input::topology
{
    class TopologySection;
    struct TopologyProcessData;

    void readTopologyFile(
        const Settings      &settings,
        TopologyProcessData &processData,
        out::LogOutput      &logOutput
    );

    [[nodiscard]] bool isNeeded(const Settings &settings);

    /**
     * @class TopologyReader
     *
     * @brief reads topology file and sets settings
     *
     */
    class TopologyReader
    {
       private:
        std::string   _fileName;
        std::ifstream _fp;

        std::vector<std::unique_ptr<TopologySection>> _topologySections;

       public:
        explicit TopologyReader(const std::string &filename);

        void read(TopologyProcessData &processData);

        [[nodiscard]] TopologySection *determineSection(
            const std::vector<std::string> &
        );

        void setFilename(const std::string_view &filename);
    };

}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_READER_HPP
