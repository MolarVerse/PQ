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

#include "ringPolymerEnergyOutput.hpp"

#include <algorithm>
#include <format>
#include <numeric>
#include <vector>

#include "physicalData.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace out
{

    /**
     * @brief sum of all ring polymer spring energies
     *
     * @param dataVector
     *
     * @return sum of all ring polymer spring energies
     */
    EnergyPerMol RingPolymerEnergyOutput::_sumOfRingPolymerEnergies(
        const std::vector<physicalData::PhysicalData> &dataVector
    )
    {
        return std::accumulate(
            dataVector.begin(),
            dataVector.end(),
            EnergyPerMol::zero(),
            [](const auto &sum, const auto &data)
            { return sum + data.get_ringPolymerEnergy(); }
        );
    }

    /**
     * @brief maximum ring polymer spring energy
     *
     * @param dataVector
     *
     * @return maximum ring polymer spring energy
     */
    EnergyPerMol RingPolymerEnergyOutput::_maxRingPolymerEnergy(
        const std::vector<physicalData::PhysicalData> &dataVector
    )
    {
        return std::ranges::max_element(
                   dataVector,
                   [](const auto &lhs, const auto &rhs)
                   {
                       return lhs.get_ringPolymerEnergy() <
                              rhs.get_ringPolymerEnergy();
                   }
        )->get_ringPolymerEnergy();
    }

    /**
     * @brief write the energy output of each ring polymer
     *
     * @details
     * 1) step
     * 2) sum of all ring polymer spring energies
     * 3) ... 2+n) ring polymer spring energies
     *
     * @param step
     * @param dataVector
     */
    void RingPolymerEnergyOutput::write(
        size_t                                         step,
        const std::vector<physicalData::PhysicalData> &dataVector
    )
    {
        _getFilePointerAndOpen() << std::format("{:10d}\t", step);

        _getFilePointerAndOpen() << std::format(
            "{:20.12f}\t",
            _sumOfRingPolymerEnergies(dataVector)
                .numerical_value_in(kcal_per_mol)
        );

        _getFilePointerAndOpen() << std::format(
            "{:20.12f}\t",
            _maxRingPolymerEnergy(dataVector).numerical_value_in(kcal_per_mol)
        );

        _getFilePointerAndOpen() << std::format(
            "{:20.12f}\t",
            _sumOfRingPolymerEnergies(dataVector)
                    .numerical_value_in(kcal_per_mol) /
                static_cast<double>(dataVector.size())
        );

        std::ranges::for_each(
            dataVector,
            [&](const auto &data)
            {
                _getFilePointerAndOpen() << std::format(
                    "{:20.12f}\t",
                    data.get_ringPolymerEnergy().numerical_value_in(
                        kcal_per_mol
                    )
                );
            }
        );

        _getFilePointerAndOpen() << '\n' << std::flush;

        _getFilePointerAndOpen() << std::flush;
    }

}   // namespace out
