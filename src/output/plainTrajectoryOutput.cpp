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

#include "plainTrajectoryOutput.hpp"

#include <cstddef>
#include <format>
#include <ios>
#include <ostream>
#include <string_view>

#include "box.hpp"
#include "defaults.hpp"
#include "frame.hpp"
#include "hybridConfigurator.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

namespace out
{
    namespace
    {
        constexpr std::size_t VEL_FILE_WIDTH = 20;

        /**
         * @brief append "name\tx\ty\tz\n" in fixed notation
         */
        void appendFixedLine(
            TextBuffer          &buffer,
            std::string_view     name,
            const linalg::Vec3D &vec
        )
        {
            buffer.left(name, textFormat::NAME_WIDTH).put('\t');
            buffer.fixed(vec[0], textFormat::FIXED_WIDTH, textFormat::PRECISION)
                .put('\t');
            buffer.fixed(vec[1], textFormat::FIXED_WIDTH, textFormat::PRECISION)
                .put('\t');
            buffer.fixed(vec[2], textFormat::FIXED_WIDTH, textFormat::PRECISION)
                .put('\n');
        }

    }   // namespace

    /**
     * @brief write the text buffer to the file and flush
     */
    void PlainTrajectoryOutput::_flushBuffer()
    {
        const auto text = _buffer.view();
        _getFilePointerAndOpen().write(
            text.data(),
            static_cast<std::streamsize>(text.size())
        );
        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief Write the header of a trajectory files
     *
     * @param frame
     */
    void PlainTrajectoryOutput::writeHeader(const Frame &frame)
    {
        const auto &pqUnits = _get_unitSettings().getPQOutputUnits();

        const auto &dimensions =
            toUnit(frame.box->get_boxDimensions(), pqUnits.box);

        const auto &angles = toUnit(frame.box->getBoxAngles(), pqUnits.angle);

        _getFilePointerAndOpen() << std::format(
            "{}  {} {} {}  {} {} {}\n",
            frame.atoms.size(),
            dimensions[0],
            dimensions[1],
            dimensions[2],
            angles[0],
            angles[1],
            angles[2]
        );
    }

    /**
     * @brief Write xyz file
     *
     * @param frame
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void PlainTrajectoryOutput::writeXyz(
        const Frame &frame,
        size_t       step,
        bool         includeMetadata
    )
    {
        writeHeader(frame);
        _writeComment(step, includeMetadata);

        _buffer.clear();

        for (const auto &atom : frame.atoms)
        {
            const auto pos = frame.box->wrapPositionIntoBox(atom.position);
            appendFixedLine(
                _buffer,
                atom.name,
                toUnit(pos, _get_unitSettings().getPQOutputUnits().position)
            );
        }

        _flushBuffer();
    }

    /**
     * @brief Write hybrid center xyz file
     *
     * @param configurator Hybrid configurator containing the inner region
     * center.
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     *
     */
    void PlainTrajectoryOutput::writeHybridCenterXyz(
        const configurator::HybridConfigurator &configurator,
        size_t                                  step,
        bool                                    includeMetadata
    )
    {
        // one dummy atom is needed to mark the inner region center
        constexpr size_t numberOfCenterAtoms = 1;
        constexpr char centerAtomName = defaults::INNER_REGION_CENTER_ATOM_NAME;

        // header line
        _getFilePointerAndOpen() << numberOfCenterAtoms << '\n';
        _writeComment(step, includeMetadata);

        _buffer.clear();
        appendFixedLine(
            _buffer,
            std::string_view(&centerAtomName, 1),
            configurator.getInnerRegionCenter().numerical_value_in(angstrom)
        );

        _flushBuffer();
    }

    /**
     * @brief Write velocities file
     *
     * @param frame
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void PlainTrajectoryOutput::writeVelocities(
        const Frame &frame,
        size_t       step,
        bool         includeMetadata
    )
    {
        writeHeader(frame);
        _writeComment(step, includeMetadata);

        _buffer.clear();

        for (const auto &atom : frame.atoms)
        {
            const auto &vel = atom.velocity.numerical_value_in(angstrom / s);

            _buffer.left(atom.name, textFormat::NAME_WIDTH).put('\t');
            _buffer.scientific(vel[0], VEL_FILE_WIDTH, textFormat::PRECISION)
                .put('\t');
            _buffer.scientific(vel[1], VEL_FILE_WIDTH, textFormat::PRECISION)
                .put('\t');
            _buffer.scientific(vel[2], VEL_FILE_WIDTH, textFormat::PRECISION)
                .put('\n');
        }

        _flushBuffer();
    }

    /**
     * @brief Write forces file
     *
     * @param frame
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void PlainTrajectoryOutput::writeForces(
        const Frame &frame,
        size_t       step,
        bool         includeMetadata
    )
    {
        writeHeader(frame);
        _writeForceComment(
            step,
            frame.totalForce().numerical_value_in(kcal_per_mol / angstrom),
            includeMetadata
        );

        _buffer.clear();

        for (const auto &atom : frame.atoms)
        {
            appendFixedLine(
                _buffer,
                atom.name,
                atom.force.numerical_value_in(kcal_per_mol / angstrom)
            );
        }

        _flushBuffer();
    }

    /**
     * @brief Write charges file
     *
     * @param frame
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void PlainTrajectoryOutput::writeCharges(
        const Frame &frame,
        size_t       step,
        bool         includeMetadata
    )
    {
        writeHeader(frame);
        _writeComment(step, includeMetadata);

        _buffer.clear();

        for (const auto &atom : frame.atoms)
        {
            _buffer.left(atom.name, textFormat::NAME_WIDTH).put('\t');
            _buffer
                .fixed(
                    atom.charge.numerical_value_in(elementary_charge),
                    textFormat::FIXED_WIDTH,
                    textFormat::PRECISION
                )
                .put('\n');
        }

        _flushBuffer();
    }

}   // namespace out
