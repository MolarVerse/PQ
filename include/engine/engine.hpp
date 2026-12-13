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

#ifndef ENGINE__ENGINE_HPP
#define ENGINE__ENGINE_HPP

#include <cstddef>
#include <memory>
#include <mstd/types.hpp>
#include <mstd/utils/members.hpp>

#include "constraints.hpp"
#include "engineOutput.hpp"
#include "forceFieldClass.hpp"
#include "interWater.hpp"
#include "intraNonBonded.hpp"
#include "intraWater.hpp"
#include "physicalData.hpp"
#include "potential.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "virial.hpp"

namespace cv
{
    class BiasManager;
    class CVSpecManager;
    class BiasSpecManager;
}   // namespace cv

namespace engine
{

    /**
     * @class Engine
     *
     * @brief Contains all the information needed to run the simulation
     *
     */
    class Engine
    {
       private:
        size_t _step = 1;

        EngineOutput _engineOutput;

        physicalData::PhysicalData     _averagePhysicalData;
        physicalData::PhysicalData     _physicalData;
        molsys::SimulationBox          _simulationBox;
        constraints::Constraints       _constraints;
        intraNonBonded::IntraNonBonded _intraNonBonded;

        std::unique_ptr<waterModel::IntraWater> _intraWater;
        std::unique_ptr<waterModel::InterWater> _interWater;

        std::shared_ptr<pot::Potential> _potential;
        std::shared_ptr<ff::ForceField> _forceField;

        std::unique_ptr<cv::BiasManager> _biasManager;

        mstd::ConstRef<Settings> _settings;

        struct Impl;
        std::unique_ptr<Impl> _impl;

       public:
        explicit Engine(const Settings &settings);
        virtual ~Engine();

        virtual void run() = 0;
        virtual void writeOutput(
            JobType /*jobType*/,
            const OutputFileSettings &outputSettings
        ) = 0;
        void deleteTmpFiles() const;

        [[nodiscard]]
        Time calculateTotalSimulationTime(
            const Time &timeStep,
            const Time &startingTime
        ) const;

        /***************************
         * standard getter methods *
         ***************************/

        GETTER(_physicalData);
        GETTER(_averagePhysicalData);

        GETTER(_simulationBox);
        GETTER(_constraints);
        GETTER(_intraNonBonded);

        [[nodiscard]] const molsys::CellList &getCellList() const;
        [[nodiscard]] molsys::CellList       &getCellList();
        [[nodiscard]]
        const std::shared_ptr<ff::ForceField> &getForceField() const;
        [[nodiscard]]
        const std::shared_ptr<pot::Potential> &getPotential() const;

        [[nodiscard]] const Settings &getSettings() const;

        [[nodiscard]] const cv::BiasManager &getBiasManager() const;

        /*************************
         * output getter methods *
         *************************/

        [[nodiscard]] EngineOutput       &getEngineOutput();
        [[nodiscard]] out::LogOutput     &getLogOutput();
        [[nodiscard]] out::StdoutOutput  &getStdoutOutput();
        [[nodiscard]] out::TimingsOutput &getTimingsOutput();

        [[nodiscard]] out::TrajOutput    &getTrajOutput();
        [[nodiscard]] out::InfoOutput    &getInfoOutput();
        [[nodiscard]] out::EnergyOutput  &getEnergyOutput();
        [[nodiscard]] out::RstFileOutput &getRstFileOutput();

        /***************************
         * make unique_ptr methods *
         ***************************/

        template <typename T>
        void makePotential(T potential);
        template <typename T>
        void makeIntraWater(T &&intraWater);

        void setBiasManager(std::unique_ptr<cv::BiasManager> biasManager);

        /********************************
         * standard getters and setters *
         ********************************/

        [[nodiscard]] size_t getStep() const;

        void setInterWater(std::unique_ptr<waterModel::InterWater> interWater);

       protected:
        INTERNAL_GETTER_FROM_PTR(_intraWater);
        INTERNAL_GETTER_FROM_PTR(_interWater);

        void _setStep(size_t step);
    };

    inline size_t Engine::getStep() const { return _step; }
}   // namespace engine

#ifndef ENGINE__ENGINE_TPP
#include "engine.tpp"   // IWYU pragma: export
#endif

#endif   // ENGINE__ENGINE_HPP
