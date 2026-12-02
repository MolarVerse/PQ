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

// Fixed-work micro-benchmark of the box coordinate transforms: wrapping into
// the box, and triclinic <-> orthogonal space conversions.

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

#include "orthorhombicBox.hpp"
#include "perfAlloc.hpp"
#include "triclinicBox.hpp"

static constexpr std::uint64_t ITERATIONS = 20000;

int main()
{
    using linalg::Vec3D;

    auto ortho = molsys::OrthorhombicBox(
        {20.0 * angstrom, 20.0 * angstrom, 20.0 * angstrom}
    );

    auto triclinic = molsys::TriclinicBox(
        {20.0 * angstrom, 20.0 * angstrom, 20.0 * angstrom},
        {80.0 * deg, 90.0 * deg, 100.0 * deg},
        false
    );

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    double sink = 0.0;
    for (std::uint64_t i = 0; i < ITERATIONS; ++i)
    {
        const double tmp = (static_cast<double>(i & 127U) * 0.3) - 19.0;
        const Pos3D  pos(tmp * angstrom, 0.5 * tmp * angstrom, -tmp * angstrom);

        sink +=
            norm(ortho.wrapPositionIntoBox(pos)).numerical_value_in(angstrom);
        sink += norm(triclinic.wrapPositionIntoBox(pos))
                    .numerical_value_in(angstrom);
        sink +=
            norm(triclinic.getInverseBoxMatrix() * pos).numerical_value_in(one);
        sink +=
            norm(triclinic.getBoxMatrix().numerical_value_in(angstrom) * pos)
                .numerical_value_in(angstrom);
    }

    std::cout << std::format("{:.6f}\n", sink);
    return 0;
}
