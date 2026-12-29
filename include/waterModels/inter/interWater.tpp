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

#ifndef WATER_MODELS__INTER__INTER_WATER_TPP
#define WATER_MODELS__INTER__INTER_WATER_TPP

#include <cstdlib>

#include "atom.hpp"
#include "hybridSettings.hpp"
#include "interWater.hpp"
#include "potential.hpp"

namespace waterModel
{
    /**
     * @brief Return the partial charge for a tagged atom.
     *
     * @tparam T Charge tag type.
     */
    template <typename T>
    Charge InterWaterStrategy::getPartialCharge(molsys::Atom & /*atom*/) const
    {
        std::abort();
    }

    /**
     * @brief Specialization for QM charge tag.
     *
     * This function returns the partial charge of an atom when the QM charge
     * tag is used. If the atom has a QM charge and the hybrid settings allow
     * the use of QM charges, it returns the QM charge. Otherwise, it falls back
     * to the atom's standard partial charge.
     */
    template <>
    inline Charge InterWaterStrategy::getPartialCharge<pot::QMChargeTag>(
        molsys::Atom &atom
    ) const
    {
        const auto useQMCharges = _hybridSettings->get_useQMCharges();

        if (atom.get_qmCharge() && useQMCharges)
            return atom.get_qmCharge().value();

        return atom.get_partialCharge();
    }

    /**
     * @brief Specialization for MM charge tag.
     *
     * This function returns the partial charge of an atom when the MM charge
     * tag is used. It always returns the atom's standard partial charge.
     */
    template <>
    inline Charge InterWaterStrategy::getPartialCharge<pot::MMChargeTag>(
        molsys::Atom &atom
    ) const
    {
        return atom.get_partialCharge();
    }

}   // namespace waterModel

#endif   //  WATER_MODELS__INTER__INTER_WATER_TPP
