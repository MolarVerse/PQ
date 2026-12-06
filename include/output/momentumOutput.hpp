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

#ifndef OUTPUT__MOMENTUM_OUTPUT_HPP
#define OUTPUT__MOMENTUM_OUTPUT_HPP

#include <cstddef>

#include "unitAwareOutput.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace out
{
    /**
     * @brief MomentumOutput inherits from Output
     *
     * @details Output file for momentum and angular momentum vectors
     *
     */
    class MomentumOutput : public UnitAwareOutput
    {
       public:
        using UnitAwareOutput::UnitAwareOutput;

        void write(size_t step, const physicalData::PhysicalData &);
    };

}   // namespace out

#endif   // OUTPUT__MOMENTUM_OUTPUT_HPP
