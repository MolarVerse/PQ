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

#include "momentumOutput.hpp"

#include <format>

#include "physicalData.hpp"
#include "units/units.hpp"

namespace out
{
    /**
     * @brief Write the momentum output
     *
     * @details The momentum output is written in the following format:
     * - step
     * - norm of momentum
     * - momentum x
     * - momentum y
     * - momentum z
     * - norm of angular momentum
     * - angular momentum x
     * - angular momentum y
     * - angular momentum z
     *
     * @param step
     * @param physicalData the physical data of the system
     */
    void MomentumOutput::write(
        size_t                            step,
        const physicalData::PhysicalData &physicalData
    )
    {
        const auto mom = physicalData.get_momentum().numerical_value_in(
            g_per_mol * angstrom / fs
        );

        const auto angularMom =
            physicalData.get_angularMomentum().numerical_value_in(
                g_per_mol * angstrom * angstrom / fs
            );

        _getFilePointerAndOpen() << std::format("{:10d}\t", step);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", norm(mom));
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", mom[0]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", mom[1]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", mom[2]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", norm(angularMom));
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", angularMom[0]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\t", angularMom[1]);
        _getFilePointerAndOpen() << std::format("{:20.5e}\n", angularMom[2]);

        _getFilePointerAndOpen() << std::flush;
    }

}   // namespace out
