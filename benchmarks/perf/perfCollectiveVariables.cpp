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

// Fixed-work micro-benchmark of the collective variables: value, difference to
// a target and bias forces of a distance, an angle and a dihedral. The atoms
// are on both sides of the box boundary, so the minimum image is needed.

#include <cstdint>
#include <format>
#include <iostream>

#include "cvs/cvInfo/cvSettings.hpp"

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "perfAlloc.hpp"
#include "perfBenchSetup.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

int main()
{
    molsys::SimulationBox   simulationBox;
    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simulationBox.setBox(orthoBox, false);

    // the first two atoms are at x = 4.0 and 4.7, the others are wrapped
    auto molecule =
        benchSetup::makeMolecule({.nAtoms = 4, .origin = 3.0}, simulationBox);
    for (auto &atom : molecule.get_atoms())
    {
        auto position = atom.get_position();
        simulationBox.applyPBC(position);
        atom.set_position(position);
    }

    const auto atomOf = [&molecule](size_t index)
    { return &molecule.get_atoms()[index]; };

    const cv::DistanceCV distance(
        CVLabel("distance"),
        std::monostate{},
        {atomOf(0), atomOf(3)}
    );
    const cv::AngleCV angle(
        CVLabel("angle"),
        std::monostate{},
        {atomOf(1), atomOf(0), atomOf(2)}
    );
    const cv::DihedralCV dihedral(
        CVLabel("dihedral"),
        std::monostate{},
        {atomOf(0), atomOf(1), atomOf(2), atomOf(3)}
    );

    const auto distanceConstant = 20.0 * kcal_per_mol / (angstrom * angstrom);
    const auto angleConstant    = 5.0 * kcal_per_mol / (rad * rad);

    const auto applyTo = [&simulationBox](
                             const auto &variable,
                             const auto &target,
                             const auto &forceConstant
                         )
    {
        const auto value = variable.calculate(simulationBox);
        static_cast<void>(variable.applyBiasForce(
            simulationBox,
            forceConstant * variable.difference(value, target)
        ));
    };

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    for (std::uint64_t i = 0; i < 20000; ++i)
    {
        applyTo(distance, 2.0 * angstrom, distanceConstant);
        applyTo(angle, 120.0 * deg, angleConstant);
        applyTo(dihedral, -160.0 * deg, angleConstant);
    }

    // read state so the loop cannot be optimized away
    std::cout << std::format(
        "{:.6f}\n",
        molecule.getAtomForce(MolecularAtomIndex{0})[0].numerical_value_in(
            kcal_per_mol / angstrom
        )
    );
    return 0;
}
