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

#ifndef UNITS__UNIT_VARIANTS_HPP
#define UNITS__UNIT_VARIANTS_HPP

#include <mstd/types.hpp>
#include <mstd/units.hpp>
#include <utility>
#include <variant>

#include "config/enums/units.hpp"
#include "units/unit_types.hpp"
#include "vector3d.hpp"

/**
 * @brief one selectable unit
 *
 * @tparam Name accepted input spelling
 * @tparam Unit unit used for the conversion
 * @tparam H5md text for H5MD files, defaults to Name
 */
template <mstd::Tag Name, auto Unit, mstd::Tag H5md = Name>
struct UnitChoice
{
    /// accepted input spelling of the unit
    static constexpr std::string_view name{Name.view()};

    /// text written to the unit attribute of H5MD files
    static constexpr std::string_view h5mdLabel{H5md.view()};

    /// unit used for the numerical conversion
    static constexpr auto unit = Unit;
};

/**
 * @brief Variant type representing a selectable unit from multiple choices.
 *
 * @tparam Choice The types of unit choices that can be selected.
 */
template <typename... Choice>
using UnitVariant = std::variant<Choice...>;

/**
 * @brief Type alias for a length unit variant, representing selectable length
 * units.
 */
using LengthUnit = UnitVariant<
    UnitChoice<"Angstrom", mstd::units::angstrom>,
    UnitChoice<"nm", mstd::units::nm>,
    UnitChoice<"pm", mstd::units::pm>,
    UnitChoice<"m", mstd::units::metre>,
    UnitChoice<"Bohr", mstd::units::bohr>>;

/**
 * @brief Type alias for a velocity unit variant, representing selectable
 * velocity units.
 */
using VelocityUnit = UnitVariant<
    UnitChoice<"Angstrom s-1", mstd::units::angstrom / mstd::units::s>,
    UnitChoice<"Angstrom fs-1", mstd::units::angstrom / mstd::units::fs>>;

/**
 * @brief Type alias for a force unit variant, representing selectable force
 * units.
 */
using ForceUnit = UnitVariant<
    UnitChoice<
        "kcal mol-1 Angstrom-1",
        mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>,
    UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>>;

/**
 * @brief Type alias for an angle unit variant, representing selectable angle
 * units.
 */
using AngleUnit = UnitVariant<
    UnitChoice<"deg", mstd::units::deg>,
    UnitChoice<"rad", mstd::units::rad>>;

/**
 * @brief Type alias for a momentum unit variant, representing selectable
 * momentum units.
 */
using MomentumUnit = UnitVariant<
    UnitChoice<
        "sqrt(eV/amu) g mol-1",
        sqrt(mstd::units::electronvolt / mstd::units::amu) * mstd::units::g /
            mstd::units::mol>,
    UnitChoice<
        "g mol-1 Angstrom fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom /
            mstd::units::fs>>;

using AngularMomentumUnit = UnitVariant<UnitChoice<
    "g mol-1 Angstrom2 fs-1",
    mstd::units::g / mstd::units::mol * mstd::units::angstrom *
        mstd::units::angstrom / mstd::units::fs>>;

/**
 * @brief Returns the label of the selected unit based on the specified style.
 *
 * @tparam Choice The type of the unit choice variant, typically a UnitVariant
 * containing multiple UnitChoice types.
 * @param choice The selected unit choice variant.
 * @param style The style in which to return the unit label (e.g., H5MD, Input,
 * Symbol).
 * @return std::string The label of the selected unit based on the specified
 * style.
 */
template <typename... Choice>
std::string unitLabel(
    const std::variant<Choice...> &choice,
    UnitLabelStyle                 style
)
{
    return std::visit(
        [style](auto choice_) -> std::string
        {
            using T = decltype(choice_);

            switch (style)
            {
                case UnitLabelStyle::H5MD: return std::string{T::h5mdLabel};
                case UnitLabelStyle::Input: return std::string{T::name};
                case UnitLabelStyle::Symbol:
                    return std::string{mp_units::unit_symbol(T::unit)};
            }

            std::unreachable();
        },
        choice
    );
}

/**
 * @brief Converts a quantity to the specified unit choice.
 *
 * @tparam Quantity The type of the quantity to convert.
 * @tparam Choice The types of unit choices that can be selected.
 * @param quantity The quantity to convert.
 * @param choice The selected unit choice variant.
 * @return The numerical value of the quantity in the specified unit.
 */
template <typename Quantity, typename... Choice>
auto toUnit(const Quantity &quantity, const std::variant<Choice...> &choice)
{
    return std::visit(
        [&](auto choice_)
        { return quantity.numerical_value_in(decltype(choice_)::unit); },
        choice
    );
}

/**
 * @brief Converts a 3D force vector to the specified force unit.
 *
 * @param forces The 3D force vector to convert.
 * @param inputUnit The selected force unit variant.
 * @return linalg::Vec3D The numerical value of the force vector in the
 * specified unit.
 */
inline linalg::Vec3D toUnit(const Force3D &forces, const ForceUnit &inputUnit)
{
    return std::visit(
        [&](auto choice) -> linalg::Vec3D
        {
            using Choice = decltype(choice);

            if constexpr (Choice::name == "kcal mol-1 Angstrom-1")
            {
                // internal force unit is already per mol
                return forces.numerical_value_in(Choice::unit);
            }
            else if constexpr (Choice::name == "eV Angstrom-1")
            {
                // eV is per particle -> remove the mol
                return (forces / mstd::units::avogadro_constant)
                    .numerical_value_in(Choice::unit);
            }
            else
            {
                static_assert(sizeof(Choice) == 0, "Unsupported force unit");
            }
        },
        inputUnit
    );
}

#endif   // UNITS__UNIT_VARIANTS_HPP
