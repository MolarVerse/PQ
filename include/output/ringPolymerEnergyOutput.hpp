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

#ifndef OUTPUT__RING_POLYMER_ENERGY_OUTPUT_HPP
#define OUTPUT__RING_POLYMER_ENERGY_OUTPUT_HPP

#include <cstddef>
#include <vector>

#include "output.hpp"
#include "units/unit_types.hpp"

class TestRingPolymerEnergyOutput;   // forward declaration

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace out
{
    /**
     * @brief RingPolymerEnergyOutput inherits from Output
     *
     * @details Output file for spring energies
     *
     */
    class RingPolymerEnergyOutput : public Output
    {
       public:
        using Output::Output;

        void write(
            size_t                                         step,
            const std::vector<physicalData::PhysicalData> &dataVector
        );

       private:
        [[nodiscard]]
        static EnergyPerMol _sumOfRingPolymerEnergies(
            const std::vector<physicalData::PhysicalData> &dataVector
        );

        [[nodiscard]]
        static EnergyPerMol _maxRingPolymerEnergy(
            const std::vector<physicalData::PhysicalData> &dataVector
        );

        friend class ::TestRingPolymerEnergyOutput;   // for unit testing
    };

}   // namespace out

#endif   // OUTPUT__RING_POLYMER_ENERGY_OUTPUT_HPP
