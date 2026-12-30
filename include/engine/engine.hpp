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

#include "units/unit_types.hpp"

namespace constraints
{
    class Constraints;
}   // namespace constraints

namespace intraNonBonded
{
    class IntraNonBonded;
}   // namespace intraNonBonded

namespace pot
{
    class Potential;
}   // namespace pot

namespace ff
{
    class ForceField;
}   // namespace ff

namespace cv
{
    class BiasManager;
    class CVSpecManager;
    class BiasSpecManager;
}   // namespace cv

namespace waterModel
{
    class IntraWater;
    class InterWater;
}   // namespace waterModel

namespace molsys
{
    class SimulationBox;
    class CellList;
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;
}   // namespace physicalData

class QMMMEnergiesTest;

struct Settings;
class OutputFileSettings;

namespace engine
{
    class EngineOutput;

    /**
     * @struct EngineData
     *
     * @brief Holds all the data required by the Engine to perform simulations
     *
     */
    struct EngineData
    {
        std::unique_ptr<EngineOutput>                   engineOutput;
        std::unique_ptr<physicalData::PhysicalData>     averagePhysicalData;
        std::unique_ptr<physicalData::PhysicalData>     physicalData;
        std::unique_ptr<constraints::Constraints>       constraints;
        std::unique_ptr<intraNonBonded::IntraNonBonded> intraNonBonded;

        std::unique_ptr<waterModel::IntraWater> intraWater;
        std::unique_ptr<waterModel::InterWater> interWater;

        std::unique_ptr<pot::Potential>        potential;
        std::unique_ptr<ff::ForceField>        forceField;
        std::unique_ptr<cv::BiasManager>       biasManager;
        std::unique_ptr<molsys::SimulationBox> simulationBox;
        std::unique_ptr<molsys::CellList>      cellList;

        explicit EngineData(const Settings &settings);
        ~EngineData();
    };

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

        std::unique_ptr<EngineOutput> _engineOutput;

        std::unique_ptr<physicalData::PhysicalData>     _averagePhysicalData;
        std::unique_ptr<physicalData::PhysicalData>     _physicalData;
        std::unique_ptr<constraints::Constraints>       _constraints;
        std::unique_ptr<intraNonBonded::IntraNonBonded> _intraNonBonded;

        std::unique_ptr<waterModel::IntraWater> _intraWater;
        std::unique_ptr<waterModel::InterWater> _interWater;

        std::unique_ptr<pot::Potential> _potential;
        std::unique_ptr<ff::ForceField> _forceField;

        std::unique_ptr<cv::BiasManager>       _biasManager;
        std::unique_ptr<molsys::SimulationBox> _simulationBox;
        std::unique_ptr<molsys::CellList>      _cellList;

        mstd::ConstRef<Settings> _settings;

       public:
        explicit Engine(const Settings &settings, EngineData &engineData);
        virtual ~Engine();

        virtual void run()         = 0;
        virtual void writeOutput() = 0;
        void         deleteTmpFiles() const;

        [[nodiscard]]
        Time calculateTotalSimulationTime(
            const Time &timeStep,
            const Time &startingTime
        ) const;

        [[nodiscard]] size_t getStep() const;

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
        INTERNAL_GETTER(_constraints);
        INTERNAL_GETTER(_settings);
        INTERNAL_GETTER(_cellList);
        INTERNAL_GETTER(_biasManager);
        INTERNAL_GETTER(_engineOutput);

        friend class ::QMMMEnergiesTest;
    };

    inline size_t Engine::getStep() const { return _step; }
}   // namespace engine

#endif   // ENGINE__ENGINE_HPP
