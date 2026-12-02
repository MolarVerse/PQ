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
 * Name: accepted input spelling, corresponds to the Name template parameter
 * Unit: unit used for the conversion, corresponds to the Unit template
 * parameter H5md: text for H5MD files, corresponds to the H5md template
 * parameter, defaults to Name
 */
template <mstd::Tag Name, auto Unit, mstd::Tag H5md = Name>
struct UnitChoice
{
    static constexpr std::string_view name{Name.view()};
    static constexpr std::string_view h5mdLabel{H5md.view()};
    static constexpr auto             unit = Unit;
};

template <typename... Choice>
using UnitVariant = std::variant<Choice...>;

using LengthUnit = UnitVariant<
    UnitChoice<"Angstrom", mstd::units::angstrom>,
    UnitChoice<"nm", mstd::units::nm>,
    UnitChoice<"pm", mstd::units::pm>,
    UnitChoice<"m", mstd::units::metre>,
    UnitChoice<"Bohr", mstd::units::bohr>>;

using VelocityUnit = UnitVariant<
    UnitChoice<"Angstrom s-1", mstd::units::angstrom / mstd::units::s>,
    UnitChoice<"Angstrom fs-1", mstd::units::angstrom / mstd::units::fs>>;

using ForceUnit = UnitVariant<
    UnitChoice<
        "kcal mol-1 Angstrom-1",
        mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>,
    UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>>;

using AngleUnit = UnitVariant<
    UnitChoice<"deg", mstd::units::deg>,
    UnitChoice<"rad", mstd::units::rad>>;

using MomentumUnit = UnitVariant<
    UnitChoice<
        "sqrt(eV/amu) g mol-1",
        sqrt(mstd::units::electronvolt / mstd::units::amu) * mstd::units::g /
            mstd::units::mol>,
    UnitChoice<
        "g mol-1 Angstrom fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom /
            mstd::units::fs>>;

template <typename... C>
std::string unitLabel(const std::variant<C...> &choice, UnitLabelStyle style)
{
    return std::visit(
        [style](auto c) -> std::string
        {
            using T = decltype(c);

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

template <typename Quantity, typename... C>
auto toUnit(const Quantity &q, const std::variant<C...> &choice)
{
    return std::visit(
        [&](auto c) { return q.numerical_value_in(decltype(c)::unit); },
        choice
    );
}

static inline linalg::Vec3D toUnit(
    const Force3D   &forces,
    const ForceUnit &inputUnit
)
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
                return (forces / avogadro_constant)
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
