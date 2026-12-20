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

#include "outputFilesSetup.hpp"

#include <string>

#include "engineOutput.hpp"
#include "generalSettings.hpp"
#include "infoOutput.hpp"
#include "logOutput.hpp"
#include "mdEngine.hpp"
#include "outputFileSettings.hpp"
#include "settings.hpp"
#include "timingsSettings.hpp"

namespace setup
{

    /**
     * @brief wrapper function to setup output files
     *
     */
    void setupOutputFiles(const Settings &settings, engine::Engine &engine)
    {
        OutputFilesSetup outputFilesSetup(settings, engine);
        outputFilesSetup.setup();

        out::LogOutput::get().writeSetup("Output Files", true);
    }

    /**
     * @brief Construct a new Output Files Setup object
     *
     * @param engine
     */
    OutputFilesSetup::OutputFilesSetup(
        const Settings &settings,
        engine::Engine &engine
    )
        : _settings(settings), _engine(engine)
    {
    }

    /**
     * @brief setup output files
     *
     */
    void OutputFilesSetup::setup()
    {
        const auto &outputFileSettings = _settings->outputFiles;

        if (isMDJobType(_settings->generalSettings.get_jobType()))
        {
            auto &mdEngine = dynamic_cast<engine::MDEngine &>(_engine);

            if (outputFileSettings.get_includeOutputMetadata())
            {
                const auto timeStep = _settings->timings.get_timeStep();
                _engine.get_engineOutput()->getEnergyOutput().writeHeader(
                    timeStep
                );
                mdEngine.get_engineOutput()
                    ->getInstantEnergyOutput()
                    .writeHeader(timeStep);
            }
        }
    }

}   // namespace setup
