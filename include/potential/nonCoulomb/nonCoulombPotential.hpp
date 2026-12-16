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

#ifndef POTENTIAL__NON_COULOMB__NON_COULOMB_POTENTIAL_HPP
#define POTENTIAL__NON_COULOMB__NON_COULOMB_POTENTIAL_HPP

#include <memory>

#include "nonCoulombPair.hpp"
#include "strongTypes.hpp"

namespace pot
{
    /**
     * @enum MixingRule
     *
     * @brief MixingRule is an enumeration for the different mixing rules
     *
     * TODO: implement the different mixing rules
     *
     */
    enum class MixingRule : std::uint8_t
    {
        NONE
    };

    /**
     * @class NonCoulombPotential
     *
     * @brief NonCoulombPotential is a base class for guff as well as force
     * field non coulomb potentials
     *
     */
    class NonCoulombPotential
    {
       private:
        MixingRule _mixingRule = MixingRule::NONE;

       public:
        virtual ~NonCoulombPotential() = default;

        [[nodiscard]]
        virtual std::shared_ptr<NonCoulombPair> getNonCoulPair(
            const std::tuple<MolType, MolType, AtomType, AtomType> &indices,
            const std::pair<VdwType, VdwType>                      &vdwTypes
        ) const = 0;

        [[nodiscard]] MixingRule getMixingRule() const;

        void setMixingRule(MixingRule mixingRule);
    };

}   // namespace pot

#endif   // POTENTIAL__NON_COULOMB__NON_COULOMB_POTENTIAL_HPP
