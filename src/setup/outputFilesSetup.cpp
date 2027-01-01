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

#include "engine.hpp"
#include "generalSettings.hpp"
#include "infoOutput.hpp"
#include "logOutput.hpp"
#include "mdEngine.hpp"
#include "outputFileSettings.hpp"
#include "timingsSettings.hpp"

namespace setup
{

    /**
     * @brief wrapper function to setup output files
     *
     */
    void setupOutputFiles(engine::Engine &engine)
    {
        OutputFilesSetup outputFilesSetup(engine);
        outputFilesSetup.setup();

        out::LogOutput::get().writeSetup("Output Files", true);
    }

    /**
     * @brief Construct a new Output Files Setup object
     *
     * @param engine
     */
    OutputFilesSetup::OutputFilesSetup(engine::Engine &engine) : _engine(engine)
    {
    }

    /**
     * @brief setup output files
     *
     * @details the metadata headers are only written if the run writes
     * energies, so output_freq = 0 leaves no energy files
     */
    void OutputFilesSetup::setup()
    {
        const auto &outputFileSettings = _engine.getSettings().outputFiles;

        if (isMDJobType(_engine.getSettings().generalSettings.get_jobType()))
        {
            auto &mdEngine = dynamic_cast<engine::MDEngine &>(_engine);

            const auto &timings = _engine.getSettings().timings;
            const auto  writesEnergies =
                timings.get_numberOfSteps() >=
                outputFileSettings.get_outputFrequency();

            if (outputFileSettings.get_includeOutputMetadata() &&
                writesEnergies)
            {
                const auto timeStep = timings.get_timeStep();
                _engine.getEnergyOutput().writeHeader(timeStep);
                mdEngine.getInstantEnergyOutput().writeHeader(timeStep);
            }
        }
    }

}   // namespace setup
