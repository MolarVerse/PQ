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
#include "intraNonBonded.hpp"
#include "potential.hpp"
#include "settings.hpp"
#include "virial.hpp"

namespace cv
{
    class BiasManager;
}   // namespace cv

namespace waterModel
{
    class IntraWater;
    class InterWater;
}   // namespace waterModel

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;
}   // namespace physicalData

class QMMMEnergiesTest;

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

        std::unique_ptr<physicalData::PhysicalData>     _averagePhysicalData;
        std::unique_ptr<physicalData::PhysicalData>     _physicalData;
        constraints::Constraints                        _constraints;
        std::unique_ptr<intraNonBonded::IntraNonBonded> _intraNonBonded;

        std::unique_ptr<waterModel::IntraWater> _intraWater;
        std::unique_ptr<waterModel::InterWater> _interWater;

        std::unique_ptr<pot::Potential> _potential;
        std::shared_ptr<ff::ForceField> _forceField;

        std::unique_ptr<cv::BiasManager>       _biasManager;
        std::unique_ptr<molsys::SimulationBox> _simulationBox;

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

        [[nodiscard]] const molsys::CellList &getCellList() const;
        [[nodiscard]] molsys::CellList       &getCellList();

        [[nodiscard]] const Settings &getSettings() const;

        [[nodiscard]] const cv::BiasManager &getBiasManager() const;

        [[nodiscard]] EngineOutput       &getEngineOutput();
        [[nodiscard]] out::TimingsOutput &getTimingsOutput();

        [[nodiscard]] out::TrajOutput    &getTrajOutput();
        [[nodiscard]] out::InfoOutput    &getInfoOutput();
        [[nodiscard]] out::EnergyOutput  &getEnergyOutput();
        [[nodiscard]] out::RstFileOutput &getRstFileOutput();

        template <typename T>
        void makeIntraWater(T &&intraWater);

        [[nodiscard]] size_t getStep() const;

        void setPotential(std::unique_ptr<pot::Potential> potential);

        void setInterWater(std::unique_ptr<waterModel::InterWater> interWater);
        void setIntraWater(std::unique_ptr<waterModel::IntraWater> intraWater);

        void setSimulationBox(
            std::unique_ptr<molsys::SimulationBox> simulationBox
        );

        void setPhysicalData(
            std::unique_ptr<physicalData::PhysicalData> physicalData
        );
        void setIntraNonBonded(
            std::unique_ptr<intraNonBonded::IntraNonBonded> intraNonBonded
        );
        void setForceField(std::shared_ptr<ff::ForceField> forceField);
        void setConstraints(
            std::unique_ptr<constraints::Constraints> constraints
        );

        GETTER(_constraints);

       protected:
        void _setStep(size_t step);

        INTERNAL_GETTER(_intraWater);
        INTERNAL_GETTER(_interWater);
        INTERNAL_GETTER(_simulationBox);
        INTERNAL_GETTER(_physicalData);
        INTERNAL_GETTER(_averagePhysicalData);
        INTERNAL_GETTER(_potential);
        INTERNAL_GETTER(_intraNonBonded);
        INTERNAL_GETTER(_forceField);

        friend class ::QMMMEnergiesTest;
    };

    inline size_t Engine::getStep() const { return _step; }
}   // namespace engine

#ifndef ENGINE__ENGINE_TPP
#include "engine.tpp"   // IWYU pragma: export
#endif

#endif   // ENGINE__ENGINE_HPP
