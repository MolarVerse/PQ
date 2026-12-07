#ifndef UNITS__UNIT_ALIASES_HPP
#define UNITS__UNIT_ALIASES_HPP

#include <mstd/units.hpp>

namespace detail
{
    // NOLINTBEGIN(readability-identifier-length)
    constexpr auto fs = mstd::units::fs;
    constexpr auto s  = mstd::units::s;

    constexpr auto angstrom  = mstd::units::angstrom;
    constexpr auto angstrom2 = angstrom * angstrom;
    constexpr auto angstrom3 = angstrom * angstrom * angstrom;

    constexpr auto angstrom_per_s  = angstrom / s;
    constexpr auto angstrom_per_fs = angstrom / fs;

    constexpr auto kcal_per_mol = mstd::units::kcal_per_mol;

    constexpr auto kcal_per_mol_per_angstrom = kcal_per_mol / angstrom;
    constexpr auto ev_per_angstrom = mstd::units::electronvolt / angstrom;

    constexpr auto kcal_per_mol_per_angstrom3 = kcal_per_mol / angstrom3;

    constexpr auto deg = mstd::units::deg;

    constexpr auto g_per_mol = mstd::units::g / mstd::units::mol;

    // momentum
    constexpr auto g_per_mol_angstrom_per_fs = g_per_mol * angstrom_per_fs;

    // angular momentum
    constexpr auto g_per_mol_angstrom2_per_fs = g_per_mol * angstrom2 / fs;

    // NOLINTEND(readability-identifier-length)
}   // namespace detail

#endif   // UNITS__UNIT_ALIASES_HPP
