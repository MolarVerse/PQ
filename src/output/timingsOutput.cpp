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

#include "timingsOutput.hpp"

#include <format>

#include "globalTimer.hpp"
#include "units/units.hpp"

namespace out
{

    /**
     * @brief Write the timings to the output file
     *
     */
    void TimingsOutput::write()
    {
        const auto timers = timings::GlobalTimer::get().sortTimers();

        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10}\t{:>10}\n",
            "Section",
            "Time [s]",
            "Time [%]"
        );

        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,
        // readability-magic-numbers) write a line consisting only of '-'
        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10}\t{:>10}\n",
            std::string(30, '-'),
            std::string(10, '-'),
            std::string(10, '-')
        );

        _getFilePointerAndOpen() << "\n";

        const auto elapsedTime =
            timings::GlobalTimer::get().calculateElapsedTime();

        // write the simulation timer
        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10.3f}\t{:>10.3f}\n",
            "Total",
            elapsedTime.numerical_value_in(s),
            100.0
        );
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,
        // readability-magic-numbers)

        _getFilePointerAndOpen() << "\n";

        // write the execution timers
        for (const auto &section : timers)
        {
            const auto name       = section.getTimerName();
            const auto time       = section.calculateElapsedTime();
            const auto percentage = (time / elapsedTime) * 100.0;

            _getFilePointerAndOpen() << std::format(
                "{:<30}\t{:>10.3f}\t{:>10.3f}\n",
                name,
                time.numerical_value_in(s),
                percentage.numerical_value_in(one)
            );
        }

        _getFilePointerAndOpen() << "\n";
        _getFilePointerAndOpen() << "\n";
        _getFilePointerAndOpen() << "\n";
        _getFilePointerAndOpen() << "\n";

        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10}\t{:>10}\t{:>10}\n",
            "Section",
            "Time [s]",
            "Time [%]",
            "RelT [%]"
        );

        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,
        // readability-magic-numbers) write a line consisting only of '-'
        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10}\t{:>10}\t{:>10}\n",
            std::string(30, '-'),
            std::string(10, '-'),
            std::string(10, '-'),
            std::string(10, '-')
        );

        _getFilePointerAndOpen() << "\n";

        // write the simulation timer
        _getFilePointerAndOpen() << std::format(
            "{:<30}\t{:>10.3f}\t{:>10.3f}\t{:>10.3f}\n",
            "Total",
            elapsedTime.numerical_value_in(s),
            100.0,
            100.0
        );
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,
        // readability-magic-numbers)

        _getFilePointerAndOpen() << "\n";

        // write the execution timers
        for (const auto &section : timers)
        {
            auto subsections = section.getTimingDetails();

            if (subsections.empty())
                continue;

            const auto name       = section.getTimerName();
            const auto time       = section.calculateElapsedTime();
            const auto percentage = (time / elapsedTime) * 100.0;

            // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,
            // readability-magic-numbers)
            _getFilePointerAndOpen() << std::format(
                "{:<30}\t{:>10.3f}\t{:>10.3f}\t{:>10.3f}\n",
                name,
                time.numerical_value_in(s),
                percentage.numerical_value_in(one),
                100.0
            );
            // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,
            // readability-magic-numbers)

            for (const auto &subSection : subsections)
            {
                const auto subName          = subSection.getName();
                const auto subTime          = subSection.calculateElapsedTime();
                const auto subPercentage    = (subTime / time) * 100.0;
                const auto subTotPercentage = (subTime / elapsedTime) * 100.0;

                _getFilePointerAndOpen() << std::format(
                    "{:<30}\t{:>10.3f}\t{:>10.3f}\t{:>10.3f}\n",
                    subName,
                    subTime.numerical_value_in(s),
                    subTotPercentage.numerical_value_in(one),
                    subPercentage.numerical_value_in(one)
                );
            }

            _getFilePointerAndOpen() << "\n";
        }

        _getFilePointerAndOpen() << std::flush;
    }

}   // namespace out
