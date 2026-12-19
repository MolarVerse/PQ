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

#include "celllist.hpp"
#include "cvs/bias/biasManager.hpp"
#include "fileSettings.hpp"
#include "interWater.hpp"
#include "intraWater.hpp"
#include "potentialBruteForce.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

namespace engine
{
    /**
     * @brief Implementation details for the Engine class.
     *
     * @details This struct holds the private members that are hidden
     * from the public interface of the Engine class.
     */
    struct Engine::Impl
    {
        molsys::CellList cellList;
    };

    /**
     * @brief Construct an Engine object with default simulation components.
     *
     * @details Initializes virial, potential, physical data, simulation box,
     * cell list, intra-non-bonded handler, force field, and constraints.
     */
    Engine::Engine(const Settings &settings)
        : _engineOutput(
              settings.outputFiles,
              settings.referenceSettings,
              settings.unitSettings
          ),
          _averagePhysicalData{std::make_unique<physicalData::PhysicalData>()},
          _physicalData{std::make_unique<physicalData::PhysicalData>()},
          _constraints{settings.constraintSettings},
          _intraWater{
              std::make_unique<waterModel::IntraWater>(settings.hybridSettings)
          },
          _interWater{
              std::make_unique<waterModel::InterWater>(settings.hybridSettings)
          },
          _potential{std::make_unique<pot::PotentialBruteForce>(settings)},
          _forceField{std::make_shared<ff::ForceField>(settings.hybridSettings
          )},
          _biasManager{std::make_unique<cv::BiasManager>()},
          _simulationBox{
              std::make_unique<molsys::SimulationBox>(molsys::SimulationBox())
          },
          _settings{settings},
          _impl{std::make_unique<Impl>()}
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

        const auto &fileSettings = getSettings().fileSettings;

        remove(fileSettings.get_qmForcesTempFile());
        remove(fileSettings.get_qmChargesTempFile());
        remove(fileSettings.get_stressTensorTempFile());
        remove(fileSettings.get_pointChargeFile());
    }

    /**
     * @brief set the inter-water interactions handler
     *
     * @param interWater The new inter-water handler to use
     */
    void Engine::setInterWater(
        std::unique_ptr<waterModel::InterWater> interWater
    )
    {
        _interWater = std::move(interWater);
    }

    /**
     * @brief set the intra-water interactions handler
     *
     * @param intraWater The new intra-water handler to use
     */
    void Engine::setIntraWater(
        std::unique_ptr<waterModel::IntraWater> intraWater
    )
    {
        _intraWater = std::move(intraWater);
    }

    /**
     * @brief take ownership of the simulation box
     *
     * @details defined out of line, because destroying the old box needs the
     * complete type, while engine.hpp only forward declares it
     *
     * @param simulationBox
     */
    void Engine::setSimulationBox(
        std::unique_ptr<molsys::SimulationBox> simulationBox
    )
    {
        _simulationBox = std::move(simulationBox);
    }

    /**
     * @brief set the potential
     *
     * @param potential The new potential to use
     */
    void Engine::setPotential(std::unique_ptr<pot::Potential> potential)
    {
        _potential = std::move(potential);
    }

    /**
     * @brief get the reference to the engine output
     *
     * @return EngineOutput&
     */
    EngineOutput &Engine::getEngineOutput() { return _engineOutput; }

    /**
     * @brief get the TimingsOutput
     *
     * @return TimingsOutput&
     */
    out::TimingsOutput &Engine::getTimingsOutput()
    {
        return _engineOutput.getTimingsOutput();
    }

    /**
     * @brief get the reference to the energy output
     *
     * @return EnergyOutput&
     */
    out::EnergyOutput &Engine::getEnergyOutput()
    {
        return _engineOutput.getEnergyOutput();
    }

    /**
     * @brief get the trajectory output
     *
     * @return out::TrajOutput&
     */
    out::TrajOutput &Engine::getTrajOutput()
    {
        return _engineOutput.getTrajOutput();
    }

    /**
     * @brief get the reference to the rst file output
     *
     * @return RstFileOutput&
     */
    out::RstFileOutput &Engine::getRstFileOutput()
    {
        return _engineOutput.getRstFileOutput();
    }

    /**
     * @brief get the reference to the info output
     *
     * @return InfoOutput&
     */
    out::InfoOutput &Engine::getInfoOutput()
    {
        return _engineOutput.getInfoOutput();
    }

    /******************************
     *                            *
     * get shared pointer methods *
     *                            *
     ******************************/

    /**
     * @brief get the shared pointer to the cell list
     *
     * @return const molsys::CellList&
     */
    const molsys::CellList &Engine::getCellList() const
    {
        return _impl->cellList;
    }

    /**
     * @brief get the reference to the cell list
     *
     * @return molsys::CellList&
     */
    molsys::CellList &Engine::getCellList() { return _impl->cellList; }

    /**
     * @brief set the current step
     *
     * @param step
     */
    void Engine::_setStep(size_t step) { _step = step; }

    /**
     * @brief get the reference to the settings
     *
     * @return const Settings&
     */
    const Settings &Engine::getSettings() const { return _settings; }

    /**
     * @brief get the manager of the collective variables and their biases
     *
     * @return const cv::BiasManager&
     */
    const cv::BiasManager &Engine::getBiasManager() const
    {
        return *_biasManager;
    }

    /**
     * @brief set the current physical data
     *
     * @param physicalData
     */
    void Engine::setPhysicalData(
        std::unique_ptr<physicalData::PhysicalData> physicalData
    )
    {
        _physicalData = std::move(physicalData);
    }

    /**
     * @brief set the force field for the engine
     *
     * @param forceField
     */
    void Engine::setForceField(std::shared_ptr<ff::ForceField> forceField)
    {
        _forceField = std::move(forceField);
    }

    /**
     * @brief set the constraints for the engine
     *
     * @param constraints
     */
    void Engine::setConstraints(
        std::unique_ptr<constraints::Constraints> constraints
    )
    {
        _constraints = std::move(*constraints);
    }

    /**
     * @brief set the intra-non-bonded interactions handler
     *
     * @param intraNonBonded
     */
    void Engine::setIntraNonBonded(
        std::unique_ptr<intraNonBonded::IntraNonBonded> intraNonBonded
    )
    {
        _intraNonBonded = std::move(intraNonBonded);
    }

}   // namespace engine
