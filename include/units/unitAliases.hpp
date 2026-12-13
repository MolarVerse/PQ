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
    constexpr auto ev           = mstd::units::electronvolt;

    constexpr auto kcal_per_mol_per_angstrom = kcal_per_mol / angstrom;
    constexpr auto ev_per_angstrom = mstd::units::electronvolt / angstrom;

    constexpr auto kcal_per_mol_per_angstrom3 = kcal_per_mol / angstrom3;

    constexpr auto deg = mstd::units::deg;

    constexpr auto g_per_mol = mstd::units::g / mstd::units::mol;

    // momentum
    constexpr auto g_per_mol_angstrom_per_fs = g_per_mol * angstrom_per_fs;

    // angular momentum
    constexpr auto g_per_mol_angstrom2_per_fs = g_per_mol * angstrom2 / fs;

    constexpr auto kelvin = mstd::units::kelvin;

    constexpr auto bar = mstd::units::bar;
    constexpr auto Pa  = mstd::units::Pa;

    // NOLINTEND(readability-identifier-length)
}   // namespace detail

#endif   // UNITS__UNIT_ALIASES_HPP
