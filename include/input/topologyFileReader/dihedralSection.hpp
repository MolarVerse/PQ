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

#ifndef INPUT__TOPOLOGY_FILE_READER__DIHEDRAL_SECTION_HPP
#define INPUT__TOPOLOGY_FILE_READER__DIHEDRAL_SECTION_HPP

#include "topologyFileForceFieldSection.hpp"
namespace input::topology
{
    /**
     * @class DihedralSection
     *
     * @brief reads dihedral section of topology file
     *
     */
    class DihedralSection : public TopologyFileForceFieldSection
    {
       private:
        static constexpr const auto* _title = "dihedrals";

       public:
        using TopologyFileForceFieldSection::TopologyFileForceFieldSection;

        [[nodiscard]] std::string        getTitle() const override;
        [[nodiscard]] static std::string getTitleStatic();

       private:
        void _processSection(
            const std::vector<std::string>& lineElements,
            size_t                          lineNumber
        ) const override;
    };
}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__DIHEDRAL_SECTION_HPP
