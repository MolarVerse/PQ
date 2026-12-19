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

#ifndef CONNECTIVITY__CONNECTIVITY_ELEMENT_HPP
#define CONNECTIVITY__CONNECTIVITY_ELEMENT_HPP

#include <mstd/utils.hpp>
#include <vector>

#include "strongTypes.hpp"

namespace molsys
{
    class Molecule;
}   // namespace molsys

namespace connectivity
{

    /**
     * @class ConnectivityElement
     *
     * @brief Represents a connectivity element between n atoms.
     *
     */
    class ConnectivityElement
    {
       private:
        std::vector<molsys::Molecule *> _molecules;
        std::vector<MolecularAtomIndex> _atomIndices;

       public:
        ConnectivityElement(
            const std::vector<molsys::Molecule *> &,
            const std::vector<MolecularAtomIndex> &
        );

        CONST_GETTER(_molecules);
        CONST_GETTER(_atomIndices);
    };

}   // namespace connectivity

#endif   // CONNECTIVITY__CONNECTIVITY_ELEMENT_HPP
