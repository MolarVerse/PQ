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

#ifndef INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_SECTION_HPP
#define INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_SECTION_HPP

#include <iosfwd>
#include <mstd/types.hpp>
#include <mstd/utils.hpp>
#include <string>
#include <vector>

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace constraints
{
    class Constraints;
}   // namespace constraints

namespace ff
{
    class ForceField;
}   // namespace ff

namespace input::topology
{
    struct TopologyProcessData
    {
        mstd::Ref<molsys::SimulationBox>    simulationBox;
        mstd::Ref<constraints::Constraints> constraints;
        mstd::Ref<ff::ForceField>           forceField;
    };

    /**
     * @class TopologySection
     *
     * @brief base class for reading topology file sections
     *
     */
    class TopologySection
    {
       private:
        std::ifstream *_fp = nullptr;

       public:
        virtual ~TopologySection() = default;

        void process(
            std::vector<std::string> &lineElements,
            size_t                   &lineNumber,
            TopologyProcessData      &processData
        );

        virtual std::string keyword() = 0;

        virtual void processSection(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            TopologyProcessData      &processData
        ) = 0;

        virtual void endedNormally(
            bool   endedNormal,
            size_t lineNumber
        ) const = 0;

        void setFp(std::ifstream *file);

       protected:
        INTERNAL_CONST_GETTER(_fp);
    };

}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_SECTION_HPP
