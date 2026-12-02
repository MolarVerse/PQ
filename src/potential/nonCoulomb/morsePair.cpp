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

#include "morsePair.hpp"

#include <cmath>

#include "units/unit_types.hpp"

namespace pot
{

    /**
     * @brief Construct a new Morse Pair:: Morse Pair object
     *
     * @param vanDerWaalsType1
     * @param vanDerWaalsType2
     * @param cutoff
     * @param params
     */
    MorsePair::MorsePair(
        ExtVdwType         vanDerWaalsType1,
        ExtVdwType         vanDerWaalsType2,
        const Pos         &cutoff,
        const MorseParams &params
    )
        : NonCoulombPair(vanDerWaalsType1, vanDerWaalsType2, cutoff),
          _params(params)
    {
    }

    /**
     * @brief Construct a new Morse Pair:: Morse Pair object
     *
     * @param cutoff
     * @param params
     */
    MorsePair::MorsePair(const Pos &cutoff, const MorseParams &params)
        : NonCoulombPair(cutoff), _params(params)
    {
    }

    /**
     * @brief Construct a new Morse Pair:: Morse Pair object
     *
     * @param cutoff
     * @param energyCutoff
     * @param forceCutoff
     * @param params
     */
    MorsePair::MorsePair(
        const Pos          &cutoff,
        const EnergyPerMol &energyCutoff,
        const Force        &forceCutoff,
        const MorseParams  &params
    )
        : NonCoulombPair(cutoff, energyCutoff, forceCutoff), _params(params)
    {
    }

    /**
     * @brief operator overload for the comparison of two MorsePair objects
     *
     * @param other
     * @return true
     * @return false
     */
    bool MorsePair::operator==(const MorsePair &other) const
    {
        auto isEq = true;

        isEq = isEq && NonCoulombPair::operator==(other);
        isEq = isEq && _params == other._params;

        return isEq;
    }

    /**
     * @brief calculates the energy and force of a MorsePair
     *
     * @param distance
     * @return std::pair<EnergyPerMol, Force>
     */
    std::pair<EnergyPerMol, Force> MorsePair::calculate(
        const Pos &distance
    ) const
    {
        const auto deltaEquilibrium = distance - _params.equilibriumDistance;
        const auto expTerm = mstd::exp(-_params.wellWidth * deltaEquilibrium);
        const auto oneMinusExpTerm = 1.0 - expTerm;

        auto energy =
            _params.dissociationEnergy * oneMinusExpTerm * oneMinusExpTerm;
        energy -= get_energyCutoff();
        energy -= get_forceCutoff() * (get_radialCutoff() - distance);

        auto force  = -2.0 * _params.dissociationEnergy * _params.wellWidth;
        force      *= expTerm * oneMinusExpTerm;
        force      -= get_forceCutoff();

        return {energy, force};
    }

}   // namespace pot
