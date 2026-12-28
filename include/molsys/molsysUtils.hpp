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

#ifndef MOLSYS__MOLSYS_UTILS_HPP
#define MOLSYS__MOLSYS_UTILS_HPP

#include <optional>

#include "units/quantity.hpp"
#include "units/unit_types.hpp"

/**
 * @brief Enumeration for the type of center calculation
 *
 * @details This enum defines the types of center calculations that can be
 * performed, either geometrical center or center of mass.
 */
enum class CenterType : std::uint8_t
{
    GeometricalCenter,
    CenterOfMass
};

namespace molsys
{
    class Atom;   // forward declaration
    class Box;    // forward declaration

    template <typename Range>
    concept AtomRange =
        std::ranges::range<Range> &&
        (std::same_as<std::ranges::range_value_t<Range>, Atom> ||
         std::same_as<std::ranges::range_value_t<Range>, Atom *>);

    template <typename Range>
    constexpr bool isAtomPointerRange =
        std::same_as<std::ranges::range_value_t<Range>, Atom *>;

    /**
     * @brief Result structure for center calculation
     *
     * @details This structure holds the results of the center calculation,
     * including displacements, weights, and the calculated center position.
     */
    struct CenterResult
    {
        std::vector<Pos3D>    displacements;
        std::vector<Quantity> weights;
        Pos3D                 center;
    };

    template <CenterType centerType, AtomRange Range>
    [[nodiscard]]
    Pos3D calcCenter(
        const Range &atoms,
        const Box   &simulationBox,
        const Pos3D &referencePoint
    );

    template <CenterType centerType, AtomRange Range>
    requires(centerType == CenterType::CenterOfMass)
    [[nodiscard]]
    Pos3D calcCenter(
        const Range        &atoms,
        const Box          &simulationBox,
        std::optional<Mass> totalMass
    );

    template <CenterType centerType, AtomRange Range>
    requires(centerType == CenterType::CenterOfMass)
    [[nodiscard]]
    Pos3D calcCenter(const Range &atoms, const Box &simulationBox);

    template <CenterType centerType, AtomRange Range>
    [[nodiscard]]
    CenterResult calcCenterFullBlown(
        const Range &atoms,
        const Box   &simulationBox,
        const Pos3D &referencePoint
    );

}   // namespace molsys

#ifndef MOLSYS__MOLSYS_UTILS_TPP
#include "molsysUtils.tpp"
#endif   // MOLSYS__MOLSYS_UTILS_TPP

#endif   // MOLSYS__MOLSYS_UTILS_HPP
