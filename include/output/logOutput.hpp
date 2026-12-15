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

#ifndef OUTPUT__LOG_OUTPUT_HPP
#define OUTPUT__LOG_OUTPUT_HPP

#include <string>
#include <vector>

#include "output.hpp"
#include "singleton.hpp"
#include "units/unit_types.hpp"

namespace out
{
    /**
     * @brief LogOutput inherits from Output
     *
     * @details Output file for log file
     *
     */
    class LogOutput : public BaseOutput, public Singleton<LogOutput>
    {
       private:
        std::vector<std::string> _pendingWarnings;

       public:
        void writeEmptyLine();
        void writeInfo(const std::string &message, bool includeStdOut);

        void writeHeader();
        void writeEndedNormally(const Time &elapsedTime, bool includeStdOut);

        void writeDensityWarning(bool includeStdOut);
        void writeInitialMomentum(const Momentum &momentum);

        void writeOptWarning(const std::string &message, bool includeStdOut);

        void writeSetup(const std::string &setup, bool includeStdOut);
        void writeSetupInfo(const std::string &setupInfo);
        void writeSetupWarning(
            const std::string &setupWarning,
            bool               includeStdOut
        );
        void writeSetupCompleted(bool includeStdOut);
        void writeRead(
            const std::string &message,
            const std::string &file,
            bool               includeStdOut
        );

        void queueWarning(const std::string &warning);
        void flushQueuedWarnings();

        void set_fileName(const std::string &fileName);
    };

}   // namespace out

#endif   // OUTPUT__LOG_OUTPUT_HPP
