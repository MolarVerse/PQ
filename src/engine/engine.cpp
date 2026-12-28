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

#include "engine.hpp"

#include <filesystem>
#include <memory>
#include <type_traits>

#include "celllist.hpp"
#include "constraints.hpp"
#include "cvs/bias/biasManager.hpp"
#include "engineOutput.hpp"
#include "fileSettings.hpp"
#include "forceFieldClass.hpp"
#include "interWater.hpp"
#include "intraNonBonded.hpp"
#include "intraWater.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

namespace engine
{
    static_assert(std::is_destructible_v<physicalData::PhysicalData>);
    static_assert(std::is_destructible_v<constraints::Constraints>);
    static_assert(std::is_destructible_v<waterModel::IntraWater>);
    static_assert(std::is_destructible_v<waterModel::InterWater>);
    static_assert(std::is_destructible_v<pot::Potential>);
    static_assert(std::is_destructible_v<ff::ForceField>);
    static_assert(std::is_destructible_v<cv::BiasManager>);
    static_assert(std::is_destructible_v<molsys::SimulationBox>);
    static_assert(std::is_destructible_v<molsys::CellList>);
    static_assert(std::is_destructible_v<intraNonBonded::IntraNonBonded>);

    /**
     * @brief Construct an EngineData object with default components.
     *
     * @param settings The simulation settings used to initialize the engine
     * data.
     */
    EngineData::EngineData(const Settings &settings)
        : engineOutput(std::make_unique<EngineOutput>(settings)),
          averagePhysicalData(std::make_unique<physicalData::PhysicalData>()),
          physicalData(std::make_unique<physicalData::PhysicalData>()),
          constraints(
              std::make_unique<constraints::Constraints>(
                  settings.constraintSettings
              )
          ),
          intraNonBonded(std::make_unique<intraNonBonded::IntraNonBonded>()),
          intraWater(
              std::make_unique<waterModel::IntraWater>(settings.hybridSettings)
          ),
          interWater(
              std::make_unique<waterModel::InterWater>(settings.hybridSettings)
          ),
          potential(nullptr),
          forceField(std::make_unique<ff::ForceField>(settings.hybridSettings)),
          biasManager(std::make_unique<cv::BiasManager>()),
          simulationBox(std::make_unique<molsys::SimulationBox>()),
          cellList(std::make_unique<molsys::CellList>())
    {
    }

    EngineData::~EngineData() = default;

    /**
     * @brief Construct an Engine object with default simulation components.
     *
     * @details Initializes virial, potential, physical data, simulation box,
     * cell list, intra-non-bonded handler, force field, and constraints.
     */
    Engine::Engine(const Settings &settings, EngineData &engineData)
        : _engineOutput(std::move(engineData.engineOutput)),
          _averagePhysicalData{std::move(engineData.averagePhysicalData)},
          _physicalData{std::move(engineData.physicalData)},
          _constraints{std::move(engineData.constraints)},
          _intraNonBonded{std::move(engineData.intraNonBonded)},
          _intraWater{std::move(engineData.intraWater)},
          _interWater{std::move(engineData.interWater)},
          _potential{
              engineData.potential ? std::move(engineData.potential) : nullptr
          },
          _forceField{std::move(engineData.forceField)},
          _biasManager{std::move(engineData.biasManager)},
          _simulationBox{std::move(engineData.simulationBox)},
          _cellList{std::move(engineData.cellList)},
          _settings{settings}
    {
    }

    Engine::~Engine() = default;

    /**
     * @brief Calculate total simulation time.
     *
     * @return Time
     */
    Time Engine::calculateTotalSimulationTime(
        const Time &timeStep,
        const Time &startingTime
    ) const
    {
        return _step * timeStep + startingTime;
    }

    /**
     * @brief Delete temporary files
     *
     * @details This function removes temporary files created during
     * calculations. The files are safely deleted using std::filesystem::remove,
     * which does not throw exceptions if the files do not exist.
     */
    void Engine::deleteTmpFiles() const
    {
        using std::filesystem::remove;

        const auto &fileSettings = _settings->fileSettings;

        remove(fileSettings.get_qmForcesTempFile());
        remove(fileSettings.get_qmChargesTempFile());
        remove(fileSettings.get_stressTensorTempFile());
        remove(fileSettings.get_pointChargeFile());
    }

    /**
     * @brief set the current step
     *
     * @param step
     */
    void Engine::_setStep(size_t step) { _step = step; }

}   // namespace engine
