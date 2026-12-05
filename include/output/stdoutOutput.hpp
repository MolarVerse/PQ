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

#ifndef OUTPUT__STDOUT_OUTPUT_HPP
#define OUTPUT__STDOUT_OUTPUT_HPP

#include "output.hpp"
#include "units/unit_types.hpp"

namespace out
{
    /**
     * @brief StdoutOutput inherits from Output
     *
     * @details Output file for stdout
     *
     */
    class StdoutOutput : public Output
    {
       public:
        using Output::Output;

        static void writeInfo(const std::string &message);

        static void writeHeader();
        static void writeEndedNormally(const Time &elapsedTime);

        static void writeDensityWarning();
        static void writeOptWarning(const std::string &message);

        static void writeSetup(const std::string &setup);
        static void writeSetupWarning(const std::string &warning);
        static void writeSetupCompleted();
        static void writeRead(const std::string &, const std::string &);
    };

}   // namespace out

#endif   // OUTPUT__STDOUT_OUTPUT_HPP
