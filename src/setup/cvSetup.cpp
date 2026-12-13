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

#include "cvSetup.hpp"

#include <memory>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "engine.hpp"

namespace setup
{
    /**
     * @brief Sets up the collective variables (CVs) in the engine.
     *
     * This function writes setup information to the standard output and the
     * engine's log, and then delegates the actual setup to the CVSetup class.
     *
     * @param engine The engine instance where the CVs will be set up.
     * @param cvSpecManager The CV specification manager containing CV
     * definitions.
     * @param biasSpecManager The bias specification manager containing bias
     * definitions.
     */
    void setupCVs(
        engine::Engine&            engine,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    )
    {
        out::StdoutOutput::writeSetup("Collective Variables");
        engine.getLogOutput().writeSetup("Collective Variables");
        CVSetup::setup(engine, cvSpecManager, biasSpecManager);
    }

    /**
     * @brief Sets up the collective variables (CVs) and bias manager in the
     * engine.
     *
     * @param engine
     * @param cvSpecManager
     * @param biasSpecManager
     */
    void CVSetup::setup(
        engine::Engine&            engine,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    )
    {
        auto cvRegistry = cv::makeCVs(
            cvSpecManager.getAllCVSpecs(),
            engine.get_simulationBox()
        );
        std::unique_ptr<cv::BiasManager> biasManager =
            std::make_unique<cv::BiasManager>(std::move(cvRegistry));

        for (const auto& biasSpec : biasSpecManager.get_specs())
        {
            biasManager->addBiasEntry(
                cv::makeBias(biasSpec, biasManager->get_cvRegistry())
            );
        }

        engine.setBiasManager(std::move(biasManager));
    }

}   // namespace setup
