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

#ifndef MOLSYS__MOLECULE_HPP
#define MOLSYS__MOLECULE_HPP

#include <cstddef>
#include <mstd/utils/members.hpp>
#include <string>
#include <vector>

#include "strongTypes.hpp"
#include "units/quantity.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class Atom;
    class Box;

    /**
     * @enum HybridZone
     * @brief Defines the zones for hybrid type calculations
     *
     * @details This enum categorizes molecules based on their distance from
     * the center of mass in hybrid calculations. The zones are assigned
     * concentrically based on radial distance thresholds.
     */
    enum class HybridZone : std::uint8_t
    {
        /** Default, molecule not assigned to any hybrid zone */
        NOT_HYBRID,

        /** Innermost region (distance ≤ core radius) */
        CORE,

        /** Inner zone layer region (core radius < distance ≤ layer radius -
           smoothing thickness) */
        LAYER,

        /** Transition region between inner and outer region (layer radius -
           smoothing thickness < distance ≤ layer radius) */
        SMOOTHING,

        /** Point charge region surrounding the inner region (layer radius <
           distance ≤ layer radius + point charge thickness) */
        POINT_CHARGE,

        /** Outer region beyond point charges (distance > layer radius + point
           charge thickness) */
        OUTER
    };

    /**
     * @class Molecule
     *
     * @brief containing all information about a molecule
     */
    class Molecule
    {
       private:
        std::string _name;
        MolType     _moltype;

        // set via molDescriptor not sum of partial charges!!!
        // 0 (neutral) as default when molecule has no moltype
        int _charge = 0;

        Pos3D _centerOfMass;

        GlobalAtomIndex _firstAtomIndex;
        size_t          _numberOfAtoms;

        // hybrid calculation related member variables
        HybridZone _hybridZone    = HybridZone::NOT_HYBRID;
        bool       _isActive      = true;
        bool       _isForcedCore  = false;
        bool       _isForcedLayer = false;
        bool       _isForcedOuter = false;

        std::optional<Quantity> _smoothingFactor;

       public:
        explicit Molecule(MolType moltype);

        bool operator==(const Molecule &other) const;

        [[nodiscard]]
        Molecule reconstruct(
            GlobalAtomIndex firstAtomIndex,
            size_t          numberOfAtoms
        ) const;

        [[nodiscard]] Quantity getSmoothingFactor() const;

        CONST_GETTER(_firstAtomIndex);
        CONST_GETTER(_numberOfAtoms);

        CONST_GETTER_SETTER(_name);
        CONST_GETTER_SETTER(_moltype);
        CONST_GETTER_SETTER(_charge);
        CONST_GETTER_SETTER(_centerOfMass);
        CONST_GETTER_SETTER(_hybridZone);
        CONST_GETTER_SETTER(_smoothingFactor);
        CONST_GETTER_SETTER(_isActive);

        CONST_GETTER_SETTER(_isForcedCore);
        CONST_GETTER_SETTER(_isForcedLayer);
        CONST_GETTER_SETTER(_isForcedOuter);
    };

}   // namespace molsys

#endif   // MOLSYS__MOLECULE_HPP
