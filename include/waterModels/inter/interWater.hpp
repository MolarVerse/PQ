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

#ifndef WATER_MODELS__INTER__INTER_WATER_HPP
#define WATER_MODELS__INTER__INTER_WATER_HPP

#include <memory>

#include "coulombPotential.hpp"
#include "nonCoulombPair.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class Box;             // forward declaration
    class SimulationBox;   // forward declaration
    class CellList;        // forward declaration
    class Atom;            // forward declaration
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

class HybridSettings;   // forward declaration
class PotentialSettings;

namespace waterModel
{
    struct InterWaterState
    {
        Charge oxygenCharge{Charge::zero()};
        Charge hydrogenCharge{Charge::zero()};
        bool   oxygenOnlyNonCoulomb{false};

        std::unique_ptr<pot::NonCoulombPair> nonCoulombPairOO;
        std::unique_ptr<pot::NonCoulombPair> nonCoulombPairOH;
        std::unique_ptr<pot::NonCoulombPair> nonCoulombPairHH;
    };

    class InterWaterStrategy
    {
       private:
        mstd::ConstRef<HybridSettings> _hybridSettings;

       public:
        explicit InterWaterStrategy(const HybridSettings &hybridSettings);
        virtual ~InterWaterStrategy() = default;

        virtual void calculate(
            const InterWaterState &,
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const std::shared_ptr<pot::CoulombPotential> &,
            const molsys::CellList &,
            const PotentialSettings &potentialSettings
        ) = 0;

        virtual void calculateCoreToOuterForces(
            const InterWaterState &,
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const std::shared_ptr<pot::CoulombPotential> &,
            const molsys::CellList &,
            const PotentialSettings &potentialSettings
        ) = 0;

        virtual void calculateLayerToOuterForces(
            const InterWaterState &,
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const std::shared_ptr<pot::CoulombPotential> &,
            const molsys::CellList &,
            const PotentialSettings &potentialSettings
        ) = 0;

        virtual void calculateOuterToOuterForces(
            const InterWaterState &,
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const std::shared_ptr<pot::CoulombPotential> &,
            const molsys::CellList &,
            const PotentialSettings &potentialSettings
        ) = 0;

        virtual void calculateHotspotSmoothingMMForces(
            const InterWaterState &,
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const std::shared_ptr<pot::CoulombPotential> &,
            const molsys::CellList &,
            const PotentialSettings &potentialSettings
        ) = 0;

        template <typename ChargeTag1, typename ChargeTag2>
        inline void calculateSingleInteraction(
            molsys::Atom                                 &atom1,
            molsys::Atom                                 &atom2,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const DistanceSquared                        &rCutSquared,
            const molsys::Box                            &box,
            const pot::NonCoulombPair                    &nonCoulPair,
            EnergyPerMol                                 &coulombEnergy,
            EnergyPerMol                                 &nonCoulombEnergy
        );

        template <typename ChargeTag1, typename ChargeTag2>
        inline void calculateSingleCoulombInteraction(
            molsys::Atom                                 &atom1,
            molsys::Atom                                 &atom2,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const DistanceSquared                        &rCutSquared,
            const molsys::Box                            &box,
            EnergyPerMol                                 &coulombEnergy
        );

        template <typename ChargeTag1, typename ChargeTag2>
        inline void calculateSingleInteractionOneWay(
            molsys::Atom                                 &atom1,
            molsys::Atom                                 &atom2,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const DistanceSquared                        &rCutSquared,
            const molsys::Box                            &box,
            const pot::NonCoulombPair                    &nonCoulPair,
            EnergyPerMol                                 &coulombEnergy,
            EnergyPerMol                                 &nonCoulombEnergy
        );

        template <typename T>
        Charge getPartialCharge(molsys::Atom &atom) const;
    };

    class InterWater
    {
       private:
        InterWaterState                     _state;
        std::unique_ptr<InterWaterStrategy> _strategy;

       public:
        explicit InterWater(const HybridSettings &hybridSettings);

        InterWater(
            InterWaterState                     state,
            std::unique_ptr<InterWaterStrategy> strategy,
            const PotentialSettings            &potentialSettings
        );

        void calculate(
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &sharedCoulombPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        );

        void calculateQMMMForces(
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &sharedCoulombPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        );

        void calculateHotspotSmoothingMMForces(
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &sharedCoulombPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        );

       private:
        void _setNonCoulombCutoffRadii(
            const PotentialSettings &potentialSettings
        ) const;
        void _initNonCoulombPairs() const;
        void _initState(const PotentialSettings &potentialSettings);
    };

    inline void InterWater::_initState(
        const PotentialSettings &potentialSettings
    )
    {
        _setNonCoulombCutoffRadii(potentialSettings);
        _initNonCoulombPairs();
    }

    class InterWaterStrategyNull : public InterWaterStrategy
    {
       public:
        using InterWaterStrategy::InterWaterStrategy;
        void calculate(
            const InterWaterState & /*state*/,
            molsys::SimulationBox & /*simulationBox*/,
            physicalData::PhysicalData & /*physicalData*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateCoreToOuterForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox & /*simulationBox*/,
            physicalData::PhysicalData & /*physicalData*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateLayerToOuterForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox & /*simulationBox*/,
            physicalData::PhysicalData & /*physicalData*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateOuterToOuterForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox & /*simulationBox*/,
            physicalData::PhysicalData & /*physicalData*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateHotspotSmoothingMMForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox & /*simulationBox*/,
            physicalData::PhysicalData & /*physicalData*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;
    };

    inline void InterWaterStrategyNull::calculate(
        const InterWaterState & /*state*/,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    inline void InterWaterStrategyNull::calculateCoreToOuterForces(
        const InterWaterState & /*state*/,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    inline void InterWaterStrategyNull::calculateLayerToOuterForces(
        const InterWaterState & /*state*/,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    inline void InterWaterStrategyNull::calculateOuterToOuterForces(
        const InterWaterState & /*state*/,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    inline void InterWaterStrategyNull::calculateHotspotSmoothingMMForces(
        const InterWaterState & /*state*/,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulPot*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    class InterWaterStrategyBruteForce : public InterWaterStrategy
    {
       public:
        using InterWaterStrategy::InterWaterStrategy;
        void calculate(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulPot,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings &potentialSettings
        ) override;

        void calculateCoreToOuterForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings &potentialSettings
        ) override;

        void calculateLayerToOuterForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings &potentialSettings
        ) override;

        void calculateOuterToOuterForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings &potentialSettings
        ) override;

        void calculateHotspotSmoothingMMForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings &potentialSettings
        ) override;
    };

    class InterWaterStrategyCellList : public InterWaterStrategy
    {
       public:
        using InterWaterStrategy::InterWaterStrategy;
        void calculate(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        ) override;

        void calculateCoreToOuterForces(
            const InterWaterState & /*state*/,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        ) override;

        void calculateLayerToOuterForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        ) override;

        void calculateOuterToOuterForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        ) override;

        void calculateHotspotSmoothingMMForces(
            const InterWaterState                        &state,
            molsys::SimulationBox                        &simulationBox,
            physicalData::PhysicalData                   &physicalData,
            const std::shared_ptr<pot::CoulombPotential> &coulPot,
            const molsys::CellList                       &cellList,
            const PotentialSettings                      &potentialSettings
        ) override;
    };

}   // namespace waterModel

#ifndef WATER_MODELS__INTER__INTER_WATER_TPP
#include "interWater.tpp"
#endif

#endif   //  WATER_MODELS__INTER__INTER_WATER_HPP
