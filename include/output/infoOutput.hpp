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

#ifndef OUTPUT__INFO_OUTPUT_HPP
#define OUTPUT__INFO_OUTPUT_HPP

#include <cstddef>
#include <string_view>

#include "energyColumns.hpp"
#include "output.hpp"
#include "units/unit_types.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

struct Settings;   // forward declaration

namespace out
{

    /**
     * @brief InfoOutput inherits from Output
     *
     * @details Output file for info file
     *
     */
    class InfoOutput : public Output
    {
       private:
        /// minimum width of the name field of an info cell
        static constexpr std::size_t _minNameWidth = 15;

        /// minimum width of the unit field of an info cell
        static constexpr std::size_t _minUnitWidth = 8;

        /// width of the name field, grows with the longest column name
        std::size_t _nameWidth = _minNameWidth;

        /// width of the unit field, grows with the longest unit label
        std::size_t _unitWidth = _minUnitWidth;

       public:
        using Output::Output;

        void write(
            const Time                       &simulationTime,
            const physicalData::PhysicalData &physicalData,
            const Settings                   &settings
        );
        void write(
            double                            effectiveStep,
            const physicalData::PhysicalData &physicalData,
            const Settings                   &settings
        );

       private:
        void                      _prepare(const EnergyColumns &columns);
        [[nodiscard]] std::size_t _lineWidth() const;
        void                      _writeHeader();
        void _writeSimulationTime(const Time &simulationTime);
        void _writeEffectiveStep(double effectiveStep);
        void _finish(const EnergyColumns &columns);
        void _writeLeft(
            double,
            const std::string_view &,
            const std::string_view &
        );
        void _writeLeftInteger(
            double,
            const std::string_view &,
            const std::string_view &
        );
        void _writeColumn(const EnergyColumn &column, bool left);
        void _writeRight();
    };

}   // namespace out

#endif /* OUTPUT__INFO_OUTPUT_HPP */
