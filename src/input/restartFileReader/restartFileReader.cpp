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

#include "restartFileReader.hpp"

#include <format>
#include <fstream>
#include <string>

#include "atomSection.hpp"
#include "boxSection.hpp"
#include "exceptions.hpp"
#include "logOutput.hpp"
#include "metaDataSection.hpp"
#include "noseHooverSection.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stepCountSection.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"
#include "version.hpp"

namespace input::restartFile
{

    /**
     * @brief Construct a new Rst File Reader:: Rst File Reader object
     *
     * @details The constructor initializes the sections of the .rst file and
     * pushes them into a vector. It also sets the fileName and the engine
     * object and with the fileName it opens the file in the ifstream object
     * _fp.
     *
     *
     * @param fileName
     */
    RestartFileReader::RestartFileReader(const std::string &fileName)
        : _fileName(fileName),
          _fp(fileName),
          _atomSection(std::make_unique<AtomSection>())
    {
        _sections.push_back(std::make_unique<BoxSection>());
        _sections.push_back(std::make_unique<NoseHooverSection>());
        _sections.push_back(std::make_unique<StepCountSection>());
        _sections.push_back(std::make_unique<MetaDataSection>());
    }

    /**
     * @brief Determines which section of the .rst file the line belongs to
     *
     * @param lineElements
     * @return RestartFileSection*
     */
    RestartFileSection *RestartFileReader::determineSection(
        std::vector<std::string> &lineElements
    )
    {
        for (const auto &section : _sections)
            if (section->keyword() ==
                utilities::toLowerAndReplaceDashesCopy(lineElements[0]))
                return section.get();

        return _atomSection.get();
    }

    /**
     * @brief Reads a restart file and calls the process function of the
     * corresponding section
     *
     * @throw exc::InputFileException if file not found
     */
    void RestartFileReader::read(
        Settings              &settings,
        molsys::SimulationBox &simulationBox,
        out::LogOutput        &logOutput
    )
    {
        std::string line;
        size_t      lineNumber = 1;

        while (getline(_fp, line))
        {
            line              = utilities::removeComments(line, "#");
            auto lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++lineNumber;
                continue;
            }

            auto *section = determineSection(lineElements);
            section->setFilePointer(&_fp);
            section->process(lineElements, lineNumber, settings, simulationBox);
            ++lineNumber;
        }

        _finalize(settings, simulationBox, logOutput);
    }

    void RestartFileReader::_finalize(
        Settings                    &settings,
        const molsys::SimulationBox &simulationBox,
        out::LogOutput              &logOutput
    ) const
    {
        _integrityCheck(settings, simulationBox, logOutput);
        _writeInfo(settings, logOutput);
    }

    void RestartFileReader::_integrityCheck(
        Settings                    &settings,
        const molsys::SimulationBox &simulationBox,
        out::LogOutput              &logOutput
    ) const
    {
        if (simulationBox.getNumberOfAtoms() == 0)
        {
            throw exc::RstFileException(
                std::format(
                    "Start file \"{}\" contains no atoms - a simulation needs "
                    "at least one atom",
                    _fileName
                )
            );
        }

        const auto stepCount = settings.timings.get_startingStepCount();

        if (isMDJobType(settings.generalSettings.get_jobType()))
        {
            if (stepCount == 0 && !settings.timings.isStartingTimeSet())
            {
                settings.timings.set_startingTimeByUser(0 * fs);
            }
            else if (!settings.timings.isStartingTimeSet())
            {
                // this entire message is only needed due to a bug we had
                // it was not possible to derive the starting and end time of a
                // simulation only from the number of steps alone it is actually
                // very common to start with a time step of 0.5 fs and later
                // applying some bond constraints to perform simulations at
                // larger time steps (see Shake algorithm) But for certain
                // features of PQ it is necessary to have an accurate starting
                // time to correctly compute cumulative times and related
                // quantities For example for the distance constraints there
                // exist a time dependent force constant that relies on the
                // accurate cumulative time to be correctly applied during all
                // parts of the simulation also after restarting
                const auto message = std::format(
                    "Starting time not set by user while step count is "
                    "non-zero -- total cumulative time not possible to "
                    "be determined. Assuming a homogeneous timestep "
                    "over all previous steps of {}. This problem can be "
                    "resolved "
                    "by providing the starting time in ps explicitly in the "
                    "restart file after the step section e.g.:\n"
                    "step 100 simulation_time 2",
                    settings.timings.get_timeStep().in(fs)
                );

                logOutput.writeSetupWarning(message);
                out::StdoutOutput::writeSetupWarning(message);
                settings.timings.set_startingTimeByUser(
                    settings.timings.get_timeStep() * stepCount
                );
            }
        }

        const auto &restartVersion =
            settings.generalSettings.get_restartVersion();
        if (!settings.generalSettings.get_ignoreRestartVersionMismatch() &&
            isValid(CURRENT_VERSION) && isValid(restartVersion))
        {
            if (CURRENT_VERSION > restartVersion)
            {
                const auto message = std::format(
                    "Restart file version mismatch: current version ({}) is "
                    "greater than the restart file version ({}). Please read "
                    "the changelog and ensure compatibility before proceeding. "
                    "This warning can be silenced by setting the "
                    "\"ignore_restart_version_mismatch\" key to true in the "
                    "input file.",
                    CURRENT_VERSION.to_string(),
                    restartVersion.to_string()
                );
                logOutput.writeSetupWarning(message);
                out::StdoutOutput::writeSetupWarning(message);
            }
            else if (CURRENT_VERSION < restartVersion)
            {
                const auto message = std::format(
                    "Restart file version mismatch: current version ({}) is "
                    "less than the restart file version ({}). This may "
                    "indicate that the restart file was created with a newer "
                    "version of the software. This error can be ignored by "
                    "setting the \"ignore_restart_version_mismatch\" key to "
                    "true in the input file.",
                    CURRENT_VERSION.to_string(),
                    restartVersion.to_string()
                );
                throw exc::InputFileException(message);
            }
        }
    }

    /**
     * @brief wrapper function to construct a RestartFileReader object and call
     * the read function
     *
     */
    void readRestartFile(
        Settings              &settings,
        molsys::SimulationBox &simulationBox,
        out::LogOutput        &logOutput
    )
    {
        if (!settings.fileSettings.isStartFileNameSetByUser())
            throw exc::InputFileException(
                "\"start_file\" not set in input file"
            );

        const auto fileName = settings.fileSettings.get_startFile();

        out::StdoutOutput::writeRead("Start File", fileName);
        logOutput.writeRead("Start File", fileName);

        RestartFileReader rstFileReader(fileName);
        rstFileReader.read(settings, simulationBox, logOutput);
    }

    /**
     * @brief writes the step information to the log file
     *
     */
    void RestartFileReader::_writeInfo(
        const Settings &settings,
        out::LogOutput &logOutput
    )
    {
        const auto &rstVersion = settings.generalSettings.get_restartVersion();

        if (isValid(rstVersion))
        {
            const auto msg =
                std::format("Restart File Version: {}", rstVersion.to_string());
            logOutput.writeSetupInfo(msg);
        }

        const auto &jobType = settings.generalSettings.get_jobType();

        if (isMDJobType(jobType))
        {
            const auto timeStep  = settings.timings.get_timeStep().in(fs);
            const auto startStep = settings.timings.get_startingStepCount();
            const auto nSteps    = settings.timings.get_numberOfSteps();
            const auto startTime = settings.timings.get_startingTime().in(ps);
            const auto deltaTime =
                settings.timings.calculateSimulationTimeOfRun().in(ps);
            const auto finalTime =
                settings.timings.calculateFinalSimulationTime().in(ps);

            std::string msg;
            msg += std::format("Time Step:              {}", timeStep) + "\n";
            msg += std::format("Starting Step Count:    {}", startStep) + "\n";
            msg += std::format("Number of steps:        {}", nSteps) + "\n";
            msg += std::format("Starting Time:          {}", startTime) + "\n";
            msg += std::format("Simulation Time of Run: {}", deltaTime) + "\n";
            msg += std::format("Total Simulation Time:  {}", finalTime) + "\n";
            logOutput.writeSetupInfo(msg);
        }
        else if (isOptJobType(jobType))
        {
            const auto  startStep = settings.timings.get_startingStepCount();
            const auto  nSteps    = settings.timings.get_numberOfSteps();
            std::string msg;
            msg += std::format(
                       "Starting Step Count:                  {}",
                       startStep
                   ) +
                   "\n";
            msg += std::format(
                       "Maximum Number of optimization steps: {}",
                       nSteps
                   ) +
                   "\n";
            logOutput.writeSetupInfo(msg);
        }

        logOutput.writeEmptyLine();
    }

}   // namespace input::restartFile
