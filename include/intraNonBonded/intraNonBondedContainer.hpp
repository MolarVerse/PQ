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

#ifndef INTRA_NON_BONDED__INTRA_NON_BONDED_CONTAINER_HPP
#define INTRA_NON_BONDED__INTRA_NON_BONDED_CONTAINER_HPP

#include <vector>

#include "strongTypes.hpp"

namespace intraNonBonded
{
    /**
     * @struct IntraNonBondedPartner
     *
     * @brief partner atom of a reference atom and whether the pair is a
     * scaled 1-4 interaction
     */
    struct IntraNonBondedPartner
    {
        MolecularAtomIndex atomIndex;
        bool               isScaled14;

        [[nodiscard]]
        bool operator==(const IntraNonBondedPartner &other) const;
    };

    using IntraNonBondedPartners = std::vector<IntraNonBondedPartner>;

    /**
     * @class IntraNonBondedContainer
     *
     * @brief represents a container for a single intra non bonded type
     */
    class IntraNonBondedContainer
    {
       private:
        MolType                             _molType;
        std::vector<IntraNonBondedPartners> _partners;

       public:
        IntraNonBondedContainer(
            MolType                                    molType,
            const std::vector<IntraNonBondedPartners> &partners
        );

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] MolType getMolType() const;
        [[nodiscard]] const std::vector<IntraNonBondedPartners> &getPartners(
        ) const;
    };

}   // namespace intraNonBonded

#endif   // INTRA_NON_BONDED__INTRA_NON_BONDED_CONTAINER_HPP
