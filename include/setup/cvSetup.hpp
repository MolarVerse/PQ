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

#ifndef SETUP__CV_SETUP_HPP
#define SETUP__CV_SETUP_HPP

#include <memory>

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    class BiasManager;       // forward declaration
    class CVSpecManager;     // forward declaration
    class BiasSpecManager;   // forward declaration
}   // namespace cv

namespace setup
{
    void setupCVs(
        std::unique_ptr<cv::BiasManager>& biasManager,
        molsys::SimulationBox&            simulationBox,
        const cv::CVSpecManager&          cvSpecManager,
        const cv::BiasSpecManager&        biasSpecManager
    );

    /**
     * @brief Class responsible for setting up collective variables (CVs) in the
     * engine.
     *
     * This class provides a static method to configure the CVs using the
     * specified CV specification manager and bias specification manager.
     */
    class CVSetup
    {
       public:
        static void setup(
            std::unique_ptr<cv::BiasManager>& biasManager,
            molsys::SimulationBox&            simulationBox,
            const cv::CVSpecManager&          cvSpecManager,
            const cv::BiasSpecManager&        biasSpecManager
        );
    };
}   // namespace setup

#endif   // SETUP__CV_SETUP_HPP
