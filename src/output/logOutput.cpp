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

#include "logOutput.hpp"

#include <format>
#include <mstd/string.hpp>
#include <ostream>
#include <string>

#include "outputMessages.hpp"
#include "stdoutOutput.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace out
{

    /**
     * @brief write an empty line to the log file
     *
     */
    void LogOutput::writeEmptyLine()
    {
        _getFilePointerAndOpen() << '\n' << std::flush;
    }

    /**
     * @brief write a message to the log file
     *
     * @param message The message to be written to the log file.
     * @param includeStdOut Whether to also print the message to the standard
     * output.
     */
    void LogOutput::writeInfo(const std::string &message, bool includeStdOut)
    {
        if (includeStdOut)
            StdoutOutput::writeInfo(message);
        _getFilePointerAndOpen() << message << '\n' << std::flush;
    }

    /**
     * @brief write header title
     *
     */
    void LogOutput::writeHeader()
    {
        _getFilePointerAndOpen() << header() << '\n' << std::flush;
    }

    /**
     * @brief write a message to the log file if the simulation ended normally
     *
     */
    void LogOutput::writeEndedNormally(
        const Time &elapsedTime,
        bool        includeStdOut
    )
    {
        if (includeStdOut)
            StdoutOutput::writeEndedNormally(elapsedTime);
        _getFilePointerAndOpen() << elapsedTimeMessage(elapsedTime) << '\n';
        _getFilePointerAndOpen() << endedNormally() << '\n' << std::flush;
    }

    /**
     * @brief write a warning message to the log file if density and box
     * dimensions are set
     *
     */
    void LogOutput::writeDensityWarning(bool includeStdOut)
    {
        if (includeStdOut)
            StdoutOutput::writeDensityWarning();
        _getFilePointerAndOpen()
            << WARNING
            << "Density and box dimensions set. Density will be ignored."
            << "\n\n"
            << std::flush;
    }

    /**
     * @brief write a warning message to the log file if the optimization did
     * not converge
     *
     * @param message The warning message to be written to the log file.
     * @param includeStdOut Whether to also print the warning message to the
     * standard output.
     */
    void LogOutput::writeOptWarning(
        const std::string &message,
        bool               includeStdOut
    )
    {
        if (includeStdOut)
            StdoutOutput::writeOptWarning(message);
        _getFilePointerAndOpen() << WARNING << message << "\n\n" << std::flush;
    }

    /**
     * @brief write initial momentum to log file
     *
     * @param momentum
     */
    void LogOutput::writeInitialMomentum(const Momentum &momentum)
    {
        _getFilePointerAndOpen() << "\n" << std::flush;

        _getFilePointerAndOpen() << std::format(
            "{}Initial momentum = {:.5e} {}*amu/fs\n",
            INFO,
            momentum.numerical_value_in(g_per_mol * angstrom / fs),
            ANGSTROM
        );

        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief write a message to inform about the start of the setup
     *
     */
    void LogOutput::writeSetup(const std::string &setup, bool includeStdOut)
    {
        if (includeStdOut)
            StdoutOutput::writeSetup(setup);
        _getFilePointerAndOpen() << setupMessage(setup) << '\n' << std::flush;
    }

    /**
     * @brief write a message to inform about the setup
     *
     */
    void LogOutput::writeSetupInfo(const std::string &setupInfo)
    {
        std::vector<std::string> lines = mstd::split(setupInfo, "\n");
        for (const auto &line : lines)
        {
            if (line.empty())
                continue;
            _getFilePointerAndOpen() << OUTPUT << line << '\n' << std::flush;
        }
    }

    /**
     * @brief write a message to issue a warning about the setup
     *
     */
    void LogOutput::writeSetupWarning(
        const std::string &setupWarning,
        bool               includeStdOut
    )
    {
        if (includeStdOut)
            StdoutOutput::writeSetupWarning(setupWarning);
        _getFilePointerAndOpen() << WARNING << setupWarning << '\n'
                                 << std::flush;
    }

    /**
     * @brief write a message to the stdout to inform that the setup is
     * completed
     *
     */
    void LogOutput::writeSetupCompleted(bool includeStdOut)
    {
        if (includeStdOut)
            StdoutOutput::writeSetupCompleted();
        _getFilePointerAndOpen() << setupCompletedMessage() << '\n'
                                 << std::flush;
    }

    /**
     * @brief write a message to inform about starting to read a file
     *
     */
    void LogOutput::writeRead(
        const std::string &message,
        const std::string &file,
        bool               includeStdOut
    )
    {
        if (includeStdOut)
            StdoutOutput::writeRead(message, file);
        _getFilePointerAndOpen() << readMessage(message, file) << '\n'
                                 << std::flush;
    }

    /**
     * @brief add a warning message that will be printed after the output file
     * has been created
     *
     */
    void LogOutput::queueWarning(const std::string &warning)
    {
        _pendingWarnings.push_back(warning);
    }

    /**
     * @brief flush pending warning messages to the output file
     *
     */
    void LogOutput::flushQueuedWarnings()
    {
        for (const auto &message : _pendingWarnings)
        {
            writeSetupWarning(message, false);
            writeEmptyLine();
        }

        _pendingWarnings.clear();
    }

    /**
     * @brief set the file name for the log output
     *
     * @details closes a currently open file and drops queued warnings, so the
     * singleton starts from a clean state
     *
     * @param fileName the name of the file to set
     */
    void LogOutput::set_fileName(const std::string &fileName)
    {
        close();
        _pendingWarnings.clear();
        _set_fileName(fileName);
    }
}   // namespace out
