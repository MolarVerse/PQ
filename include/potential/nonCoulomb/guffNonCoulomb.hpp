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

#ifndef POTENTIAL__NON_COULOMB__GUFF_NON_COULOMB_HPP
#define POTENTIAL__NON_COULOMB__GUFF_NON_COULOMB_HPP

#include <cstddef>
#include <vector>

#include "nonCoulombPotential.hpp"

namespace pot
{
    /**
     * @class GuffNonCoulomb
     *
     * @brief inherits NonCoulombPotential
     *
     */
    class GuffNonCoulomb : public NonCoulombPotential
    {
       private:
        std::vector<std::vector<
            std::vector<std::vector<std::shared_ptr<NonCoulombPair>>>>>
            _guffNonCoulombPairs;

       public:
        void resizeGuff(size_t);
        void resizeGuff(size_t, size_t);
        void resizeGuff(size_t, size_t, size_t);
        void resizeGuff(size_t, size_t, size_t, size_t);

        /***************************
         * standard setter methods *
         ***************************/

        void setGuffNonCoulPair(
            const std::tuple<MolType, MolType, AtomType, AtomType> &indices,
            const std::shared_ptr<NonCoulombPair> &
        );

        /***************************
         * standard setter methods *
         ***************************/

        [[nodiscard]]
        std::shared_ptr<NonCoulombPair> getNonCoulPair(
            const std::tuple<MolType, MolType, AtomType, AtomType> &indices,
            const std::pair<VdwType, VdwType> & /*vdwTypes*/
        ) const override;

        [[nodiscard]] std::vector<std::vector<
            std::vector<std::vector<std::shared_ptr<NonCoulombPair>>>>>
        getNonCoulombPairs() const;

        [[nodiscard]] static size_t getMolType1(const std::vector<size_t> &);
        [[nodiscard]] static size_t getMolType2(const std::vector<size_t> &);
        [[nodiscard]] static size_t getAtomType1(const std::vector<size_t> &);
        [[nodiscard]] static size_t getAtomType2(const std::vector<size_t> &);
    };

}   // namespace pot

#endif   // POTENTIAL__NON_COULOMB__GUFF_NON_COULOMB_HPP
