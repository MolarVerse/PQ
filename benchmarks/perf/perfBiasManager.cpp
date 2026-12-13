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

// Fixed-work micro-benchmark of the enhanced sampling work of every MD step:
// BiasManager::apply() calculates all collective variables, applies all biases
// and adds their energy and virial to the physical data.

#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "perfAlloc.hpp"
#include "perfBenchSetup.hpp"
#include "perfCVSetup.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/units.hpp"

int main()
{
    constexpr std::size_t nMolecules = 8;

    const auto simulationBox = benchSetup::makePopulatedBox(
        {.nMolecules = nMolecules, .nAtomsPerMol = 4}
    );
    auto biasManager  = benchSetup::makeBiasManager(simulationBox, nMolecules);
    auto physicalData = physicalData::PhysicalData();

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    for (std::uint64_t i = 0; i < 2000; ++i)
    {
        biasManager.apply(simulationBox, physicalData);
    }

    // read state so the loop cannot be optimized away
    std::cout << std::format(
        "{:.6f}\n",
        physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol) +
            physicalData.get_virial()[0][0].numerical_value_in(kcal_per_mol)
    );
    return 0;
}
