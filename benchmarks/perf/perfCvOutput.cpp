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

// Fixed-work micro-benchmark of the enhanced sampling file: one line with all
// collective variables and bias energies per iteration. The formatting is CPU
// work that callgrind counts.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "cvOutput.hpp"
#include "perfAlloc.hpp"
#include "perfBenchSetup.hpp"
#include "perfCVSetup.hpp"
#include "physicalData.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"

int main()
{
    constexpr std::size_t nMolecules = 8;

    const auto simulationBox = benchSetup::makePopulatedBox(
        {.nMolecules = nMolecules, .nAtomsPerMol = 4}
    );
    std::unique_ptr<cv::BiasManager> biasManager;
    benchSetup::makeBiasManager(biasManager, simulationBox, nMolecules);
    auto physicalData = physicalData::PhysicalData();
    biasManager->apply(simulationBox, physicalData);

    const auto directory =
        std::filesystem::temp_directory_path() / "pq_perf_cv_output";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);

    const UnitSettings unitSettings;
    const auto         fileName = (directory / "run.cv").string();
    out::CvOutput      output{fileName, unitSettings};

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    for (std::uint64_t i = 0; i < 1000; ++i)
    {
        output.write(i, static_cast<double>(i) * ps, *biasManager);
    }

    output.close();

    // read state so the loop cannot be optimized away: the number of bytes
    // written
    const auto bytes = std::filesystem::file_size(fileName);

    std::filesystem::remove_all(directory);
    std::cout << bytes << "\n";
    return 0;
}
