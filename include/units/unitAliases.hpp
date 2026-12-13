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

    // amount of substance units
    constexpr auto mol = mstd::units::mol;

    // mass units
    constexpr auto amu = mstd::units::amu;
    constexpr auto g   = mstd::units::g;

    // time units
    constexpr auto fs = mstd::units::fs;
    constexpr auto s  = mstd::units::s;

    // length units
    constexpr auto angstrom  = mstd::units::angstrom;
    constexpr auto angstrom2 = angstrom * angstrom;
    constexpr auto angstrom3 = angstrom * angstrom * angstrom;

    constexpr auto cm  = mstd::units::cm;
    constexpr auto cm3 = cm * cm * cm;

    constexpr auto m    = mstd::units::metre;
    constexpr auto nm   = mstd::units::nm;
    constexpr auto pm   = mstd::units::pm;
    constexpr auto bohr = mstd::units::bohr;

    // velocity units
    constexpr auto angstrom_per_s  = angstrom / s;
    constexpr auto angstrom_per_fs = angstrom / fs;

    // energy units
    constexpr auto kcal_per_mol = mstd::units::kcal_per_mol;
    constexpr auto ev           = mstd::units::electronvolt;

    // force units
    constexpr auto kcal_per_mol_per_angstrom = kcal_per_mol / angstrom;
    constexpr auto ev_per_angstrom           = ev / angstrom;

    // volumetric force units (stress)
    constexpr auto kcal_per_mol_per_angstrom3 = kcal_per_mol / angstrom3;

    // angular units
    constexpr auto deg = mstd::units::deg;
    constexpr auto rad = mstd::units::rad;

    // molar mass units
    constexpr auto g_per_mol = g / mol;

    // momentum units
    constexpr auto g_per_mol_angstrom_per_fs = g_per_mol * angstrom_per_fs;

    // angular momentum units
    constexpr auto g_per_mol_angstrom2_per_fs = g_per_mol * angstrom2 / fs;

    // temperature units
    constexpr auto kelvin = mstd::units::kelvin;

    // pressure units
    constexpr auto bar = mstd::units::bar;
    constexpr auto Pa  = mstd::units::Pa;

    // density units
    constexpr auto g_per_cm3 = g / cm3;

    // NOLINTEND(readability-identifier-length)
}   // namespace detail

#endif   // UNITS__UNIT_ALIASES_HPP
