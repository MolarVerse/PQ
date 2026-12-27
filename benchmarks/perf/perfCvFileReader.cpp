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

// Fixed-work micro-benchmark of the CV file reader: a file with collective
// variables of all types and a bias on each of them is generated outside the
// measured part and read in every iteration.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>

#include "cvs/cvInfo/cvSpecManager.hpp"

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "cvs/bias/biasSpec.hpp"
#include "input/cvFileReader/cvFileReader.hpp"
#include "perfAlloc.hpp"

namespace
{
    void writeCVFile(
        const std::filesystem::path &fileName,
        std::size_t                  nMolecules
    )
    {
        std::ofstream file(fileName);

        file << "CVS\n";
        for (std::size_t mol = 0; mol < nMolecules; ++mol)
        {
            const auto first = (4 * mol) + 1;
            file << std::format(
                "distance_{0} distance atoms={1},{4}\n"
                "angle_{0} angle atoms={2},{1},{3}\n"
                "dihedral_{0} dihedral atoms={1}-{4}   # all four atoms\n",
                mol,
                first,
                first + 1,
                first + 2,
                first + 3
            );
        }

        file << "END\n\nBIAS\n";
        for (std::size_t mol = 0; mol < nMolecules; ++mol)
        {
            file << std::format(
                "harmonic cv=distance_{0} target=3.5 k=20.0\n"
                "harmonic cv=angle_{0} target=120.0 k=5.0\n"
                "harmonic cv=dihedral_{0} target=-160.0 k=2.5\n",
                mol
            );
        }
        file << "END\n";
    }
}   // namespace

int main()
{
    const auto directory =
        std::filesystem::temp_directory_path() / "pq_perf_cv_file_reader";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);

    const auto fileName = directory / "cv.dat";
    writeCVFile(fileName, 20);

    std::size_t specs = 0;

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    for (std::uint64_t i = 0; i < 50; ++i)
    {
        cv::CVSpecManager   cvSpecManager;
        cv::BiasSpecManager biasSpecManager;

        input::cv::CVFileReader reader(fileName.string());
        reader.read(cvSpecManager, biasSpecManager);

        specs += cvSpecManager.get_specs().size() +
                 biasSpecManager.get_specs().size();
    }

    std::filesystem::remove_all(directory);

    // read state so the loop cannot be optimized away
    std::cout << specs << "\n";
    return 0;
}
