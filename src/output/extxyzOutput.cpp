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

#include "extxyzOutput.hpp"

#include <cstddef>
#include <initializer_list>
#include <ios>
#include <ostream>
#include <ranges>
#include <string_view>

#include "box.hpp"
#include "frame.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"

namespace out
{
    /**
     * @brief write one frame
     *
     * @details the comment line holds the cell vectors, the step, the
     * potential energy, virial and the units;
     * atoms are written in molecule order
     *
     * @param frame
     * @param step
     */
    void ExtxyzOutput::write(const Frame &frame, size_t step)
    {
        using textFormat::FIXED_WIDTH;
        using textFormat::NAME_WIDTH;
        using textFormat::PRECISION;

        constexpr std::size_t velocityWidth    = 20;
        constexpr int         latticePrecision = 8;
        constexpr int         energyPrecision  = 10;

        const auto &units = _get_unitSettings().getPQOutputUnits();

        const auto matrix = toUnit(frame.box->getBoxMatrix(), units.box);

        _buffer.clear();
        _buffer.left(frame.atoms.size(), 0).put('\n');

        _buffer.append("Lattice=\"");
        for (std::size_t vector = 0; vector < 3; ++vector)
        {
            for (std::size_t i = 0; i < 3; ++i)
            {
                if (vector + i > 0)
                {
                    _buffer.put(' ');
                }

                _buffer.fixed(matrix[i][vector], 0, latticePrecision);
            }
        }

        _buffer.append("\" Properties=")
            .append("species:S:1:pos:R:3:vel:R:3:forces:R:3:charge:R:1");
        _buffer.append(" pbc=\"T T T\" step=").left(step, 0);
        _buffer.append(" energy=")
            .fixed(
                toUnit(frame.potentialEnergy, units.energy),
                0,
                energyPrecision
            );
        _buffer.append(" virial=");
        _appendTensor(toUnit(frame.virial, units.virial));
        _appendUnits(units);
        _buffer.put('\n');

        for (const auto &atom : frame.atoms)
        {
            const auto pos = toUnit(
                frame.box->wrapPositionIntoBox(atom.position),
                units.position
            );

            _buffer.left(atom.name, NAME_WIDTH);

            for (const double value : {pos[0], pos[1], pos[2]})
            {
                _buffer.put(' ').fixed(value, FIXED_WIDTH, PRECISION);
            }

            const auto vel   = toUnit(atom.velocity, units.velocity);
            const auto force = toUnit(atom.force, units.force);

            for (const double value : {vel[0], vel[1], vel[2]})
            {
                _buffer.put(' ').scientific(value, velocityWidth, PRECISION);
            }

            for (const double value : {force[0], force[1], force[2]})
            {
                _buffer.put(' ').fixed(value, FIXED_WIDTH, PRECISION);
            }

            _buffer.put(' ').fixed(
                atom.charge.numerical_value_in(elementary_charge),
                FIXED_WIDTH,
                PRECISION
            );
            _buffer.put('\n');
        }

        const auto text = _buffer.view();
        _getFilePointerAndOpen().write(
            text.data(),
            static_cast<std::streamsize>(text.size())
        );
        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief append a tensor as 9 quoted numbers in row-major order
     *
     * @param tensor
     */
    void ExtxyzOutput::_appendTensor(const linalg::tensor3D &tensor)
    {
        const auto values = tensor.toStdVector();

        _buffer.put('"').scientific(values.front(), 0, textFormat::PRECISION);

        for (const double value : values | std::views::drop(1))
        {
            _buffer.put(' ').scientific(value, 0, textFormat::PRECISION);
        }

        _buffer.put('"');
    }

    /**
     * @brief append units=pq, or units=custom and the unit of every quantity
     *
     * @param outputUnits
     */
    void ExtxyzOutput::_appendUnits(const OutputUnits &outputUnits)
    {
        using enum UnitLabelStyle;

        if (_isPQUnits(outputUnits))
        {
            _buffer.append(" units=pq");
            return;
        }

        _buffer.append(" units=custom");
        _appendUnitKey("Lattice", unitLabel(outputUnits.box, Input));
        _appendUnitKey("pos", unitLabel(outputUnits.position, Input));
        _appendUnitKey("vel", unitLabel(outputUnits.velocity, Input));
        _appendUnitKey("forces", unitLabel(outputUnits.force, Input));
        _appendUnitKey("energy", unitLabel(outputUnits.energy, Input));
        _appendUnitKey("virial", unitLabel(outputUnits.virial, Input));
    }

    /**
     * @brief append key_units="unit"
     *
     * @param key
     * @param unit
     */
    void ExtxyzOutput::_appendUnitKey(
        std::string_view key,
        std::string_view unit
    )
    {
        _buffer.put(' ').append(key).append("_units=\"").append(unit).put('"');
    }

    /**
     * @brief whether every quantity in the file uses the PQ default unit
     *
     * @param outputUnits
     * @return true if box, position, velocity, force, energy and virial are
     * in PQ units
     */
    bool ExtxyzOutput::_isPQUnits(const OutputUnits &outputUnits)
    {
        return outputUnits.box.index() == PQUnitDefaults.box.index() &&
               outputUnits.position.index() ==
                   PQUnitDefaults.position.index() &&
               outputUnits.velocity.index() ==
                   PQUnitDefaults.velocity.index() &&
               outputUnits.force.index() == PQUnitDefaults.force.index() &&
               outputUnits.energy.index() == PQUnitDefaults.energy.index() &&
               outputUnits.virial.index() == PQUnitDefaults.virial.index();
    }

}   // namespace out
