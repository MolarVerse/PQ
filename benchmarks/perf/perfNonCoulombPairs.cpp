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

// Fixed-work micro-benchmark of the non-Coulomb pair kernels
// (Lennard-Jones, Buckingham, Morse).

#include <cstdint>
#include <cstdio>
#include <format>
#include <iostream>

#include "units/units.hpp"

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "buckinghamPair.hpp"
#include "lennardJonesPair.hpp"
#include "morsePair.hpp"
#include "perfAlloc.hpp"

static constexpr std::uint64_t ITERATIONS = 20000;

int main()
{
    auto lj = pot::LennardJonesPair(
        9.0 * angstrom,
        LJParams{
            .c6  = 2.0 * kcal_per_mol * angstrom6,
            .c12 = 3.0 * kcal_per_mol * angstrom12
        }
    );
    auto buck = pot::BuckinghamPair(
        9.0 * angstrom,
        BuckinghamParams{
            .scaling = 1.0 * kcal_per_mol,
            .dRho    = 0.3 / angstrom,
            .c6      = 2.0 * kcal_per_mol * angstrom6
        }
    );
    auto morse = pot::MorsePair(
        9.0 * angstrom,
        MorseParams{
            .dissociationEnergy  = 1.0 * kcal_per_mol,
            .wellWidth           = 2.0 / angstrom,
            .equilibriumDistance = 1.5 * angstrom
        }
    );

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    double sink = 0.0;
    for (std::uint64_t i = 0; i < ITERATIONS; ++i)
    {
        const double distance =
            1.0 + (static_cast<double>(i & 255U) * 0.03);   // within cutoff

        const auto [eLj, fLj]       = lj.calculate(distance * angstrom);
        const auto [eBuck, fBuck]   = buck.calculate(distance * angstrom);
        const auto [eMorse, fMorse] = morse.calculate(distance * angstrom);

        sink += eLj.numerical_value_in(kcal_per_mol) +
                fLj.numerical_value_in(kcal_per_mol / angstrom) +
                eBuck.numerical_value_in(kcal_per_mol) +
                fBuck.numerical_value_in(kcal_per_mol / angstrom) +
                eMorse.numerical_value_in(kcal_per_mol) +
                fMorse.numerical_value_in(kcal_per_mol / angstrom);
    }

    std::cout << std::format("{:.6f}\n", sink);
    return 0;
}
