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

#ifndef SETUP__SETUP_HPP
#define SETUP__SETUP_HPP

#include <memory>

#include "enums/jobType.hpp"
namespace engine
{
    class Engine;                 // forward declaration
    struct MDEngineData;          // forward declaration
    struct EngineData;            // forward declaration
    struct OptEngineData;         // forward declaration
    struct QMCapableEngineData;   // forward declaration
}   // namespace engine

struct Settings;

namespace timings
{
    class Timer;   // forward declaration
}   // namespace timings

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

struct Settings;

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace constraints
{
    class Constraints;   // forward declaration
}   // namespace constraints

namespace ff
{
    class ForceField;   // forward declaration
}   // namespace ff

namespace pot
{
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

namespace intraNonBonded
{
    class IntraNonBonded;   // forward declaration
}   // namespace intraNonBonded

namespace cv
{
    class CVSpecManager;     // forward declaration
    class BiasSpecManager;   // forward declaration
}   // namespace cv

/**
 * @namespace setup
 *
 * @note
 *  This namespace contains all the functions that are used to setup the
 *  simulation. This includes reading the input file, the moldescriptor,
 *  the rst file, the guff.dat file, and post processing the setup.
 *
 */
namespace setup
{
    void setupRequestedJob(
        std::unique_ptr<engine::Engine>& engine,
        Settings&                        settings
    );

    void startSetup();
    void endSetup();

    void readFiles(
        Settings&                       settings,
        molsys::SimulationBox&          simulationBox,
        constraints::Constraints&       constraints,
        ff::ForceField&                 forceField,
        pot::NonCoulombPotential*       nonCoulombPotential,
        intraNonBonded::IntraNonBonded& intraNonBonded
    );
    void setupEngine(
        const Settings&                            settings,
        std::unique_ptr<pot::NonCoulombPotential>& nonCoulombPotential,
        engine::MDEngineData&                      mdEngineData,
        engine::EngineData&                        engineData,
        engine::OptEngineData&                     optEngineData,
        engine::QMCapableEngineData&               qmCapableEngineData,
        const cv::CVSpecManager&                   cvSpecManager,
        const cv::BiasSpecManager&                 biasSpecManager
    );

    void writeEngineSetupInfo(JobType jobType);
}   // namespace setup

#endif   // SETUP__SETUP_HPP
