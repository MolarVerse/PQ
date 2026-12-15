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

#include "virialOutput.hpp"

#include <format>

#include "physicalData.hpp"
#include "unitSettings.hpp"

namespace out
{

    /**
     * @brief Write the virial output
     *
     * @details The virial output is written in the following format:
     * - step
     * - v_xx
     * - v_xy
     * - v_xz
     * - v_yx
     * - v_yy
     * - v_yz
     * - v_zx
     * - v_zy
     * - v_zz
     *
     * @param step
     * @param physicalData the physical data of the system
     */
    void VirialOutput::write(
        size_t                            step,
        const physicalData::PhysicalData &physicalData
    )
    {
        const auto virial = toUnit(
            physicalData.get_virial(),
            _get_unitSettings().getPQOutputUnits().virial
        );

        _getFilePointerAndOpen() << std::format("{:10d}\t", step);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[0][0]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[0][1]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[0][2]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[1][0]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[1][1]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[1][2]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[2][0]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", virial[2][1]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\n", virial[2][2]);

        _getFilePointerAndOpen() << std::flush;
    }

}   // namespace out
