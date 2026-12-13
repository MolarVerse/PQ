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

#include "infoOutput.hpp"

#include <algorithm>
#include <format>
#include <string>

#include "energyColumns.hpp"
#include "globalTimer.hpp"
#include "timerId.hpp"
#include "units/units.hpp"

namespace out
{
    namespace
    {
        /// characters of a line that do not depend on the name and unit
        /// fields: borders, separators, two value fields of 15
        constexpr std::size_t fixedLineWidth = 43;

        /// characters of the empty right half of a row besides the name and
        /// unit fields
        constexpr std::size_t fixedEmptyRightWidth = 20;
    }   // namespace
    /**
     * @brief Prepare the info output file for writing
     *
     * @details Closes the current file pointer, opens the info output file,
     * sets the width of the unit field from the longest unit label and
     * writes the header.
     *
     * @param columns the columns that are written to the info file
     */
    void InfoOutput::_prepare(const EnergyColumns &columns)
    {
        _nameWidth = _minNameWidth;
        _unitWidth = _minUnitWidth;

        for (const auto &column : columns.get())
        {
            _nameWidth = std::max(_nameWidth, column.name.size());
            _unitWidth = std::max(_unitWidth, column.unit.size());
        }

        _getFilePointerAndOpen().close();
        _openFile();
        _writeHeader();
    }

    /**
     * @brief Write the simulation time to the info output
     *
     * @param simulationTime the current simulation time of the system
     */
    void InfoOutput::_writeSimulationTime(const Time &simulationTime)
    {
        _writeLeft(
            simulationTime.numerical_value_in(ps),
            "SIMULATION-TIME",
            "ps"
        );
    }

    /**
     * @brief Write the effective step to the info output
     *
     * @param effectiveStep the current effective step of the simulation
     */
    void InfoOutput::_writeEffectiveStep(double effectiveStep)
    {
        _writeLeft(effectiveStep, "EFFECTIVE STEPS", "-");
    }

    /**
     * @brief Finish writing the info output
     *
     * @details writes the columns of EnergyColumns, the same list as the
     * energy file, two per row after the time cell
     *
     */
    void InfoOutput::_finish(const EnergyColumns &columns)
    {
        auto left = false;

        for (const auto &column : columns.get())
        {
            _writeColumn(column, left);

            if (left && column.aloneInInfoRow)
            {
                _writeRight();
            }
            else
            {
                left = !left;
            }
        }

        _getFilePointerAndOpen()
            << std::format("{:-^{}}", "", _lineWidth()) << "\n\n";

        _getFilePointerAndOpen().flush();
    }

    /**
     * @brief write info file with the current simulation time
     *
     * @param simulationTime
     * @param physicalData the physical data of the system
     * @param settings the simulation settings
     */
    void InfoOutput::write(
        const Time                       &simulationTime,
        const physicalData::PhysicalData &physicalData,
        const Settings                   &settings
    )
    {
        auto _ = scopedTimer(TimerId::Output, "InfoOutput");

        const EnergyColumns columns(physicalData, settings);

        _prepare(columns);

        _writeSimulationTime(simulationTime);

        _finish(columns);
    }

    /**
     * @brief write info file with effective step
     *
     * @param effectiveStep
     * @param physicalData the physical data of the system
     * @param settings the simulation settings
     */
    void InfoOutput::write(
        double                            effectiveStep,
        const physicalData::PhysicalData &physicalData,
        const Settings                   &settings
    )
    {
        auto _ = scopedTimer(TimerId::Output, "InfoOutput");

        const EnergyColumns columns(physicalData, settings);

        _prepare(columns);

        _writeEffectiveStep(effectiveStep);

        _finish(columns);
    }

    /**
     * @brief total width of a line of the info file
     *
     * @details two cells of name field + 15 (value) + unit field each, plus
     * separators and borders; 89 for the minimum unit width of 8
     *
     * @return std::size_t
     */
    std::size_t InfoOutput::_lineWidth() const
    {
        return fixedLineWidth + (2 * (_nameWidth + _unitWidth));
    }

    /**
     * @brief write header of info file
     *
     */
    void InfoOutput::_writeHeader()
    {
        const auto width = _lineWidth();

        _getFilePointerAndOpen() << std::format("{:-^{}}", "", width) << '\n';

        _getFilePointerAndOpen()
            << '|' << std::format("{:^{}}", "PQ info file", width - 2) << '|'
            << '\n';

        _getFilePointerAndOpen() << std::format("{:-^{}}", "", width) << '\n';
    }

    /**
     * @brief write left column of info file
     *
     * @param value
     * @param name
     * @param unit
     */
    void InfoOutput::_writeLeft(
        double                  value,
        const std::string_view &name,
        const std::string_view &unit
    )
    {
        _getFilePointerAndOpen() << std::format(
            "|   {:<{}} {:15.5f} {:<{}} ",
            name,
            _nameWidth,
            value,
            unit,
            _unitWidth
        );
    }

    /**
     * @brief write left column of info file
     *
     * @param value
     * @param name
     * @param unit
     */
    void InfoOutput::_writeLeftInteger(
        double                  value,
        const std::string_view &name,
        const std::string_view &unit
    )
    {
        _getFilePointerAndOpen() << std::format(
            "|   {:<{}} {:15d} {:<{}} ",
            name,
            _nameWidth,
            static_cast<int>(value),
            unit,
            _unitWidth
        );
    }

    /**
     * @brief write one energy column into the left or right half of a row
     *
     * @param column
     * @param left
     */
    void InfoOutput::_writeColumn(const EnergyColumn &column, bool left)
    {
        const auto value = column.format == EnergyColumnFormat::SCIENTIFIC
                               ? std::format("{:15.1e}", column.value)
                               : std::format("{:15.5f}", column.value);

        if (left)
        {
            _getFilePointerAndOpen() << std::format(
                "|   {:<{}} {} {:<{}} ",
                column.name,
                _nameWidth,
                value,
                column.unit,
                _unitWidth
            );
        }
        else
        {
            _getFilePointerAndOpen() << std::format(
                "{:<{}} {} {:<{}}   |\n",
                column.name,
                _nameWidth,
                value,
                column.unit,
                _unitWidth
            );
        }
    }

    /**
     * @brief write empty right column to info file
     *
     */
    void InfoOutput::_writeRight()
    {
        _getFilePointerAndOpen() << std::format(
            "{:<{}}|\n",
            "",
            fixedEmptyRightWidth + _nameWidth + _unitWidth
        );
    }

}   // namespace out
