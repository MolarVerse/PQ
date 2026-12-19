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

#ifndef OPT__EVALUATOR__HESSIAN_BUILDER_HPP
#define OPT__EVALUATOR__HESSIAN_BUILDER_HPP

#include <memory>
#include <vector>

#include "celllist.hpp"
#include "enums/hessian.hpp"
#include "units/unit_types.hpp"

namespace intraNonBonded
{
    class IntraNonBonded;   // forward declaration
}   // namespace intraNonBonded

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace pot
{
    class Potential;   // forward declaration
}   // namespace pot

namespace ff
{
    class ForceField;
}   // namespace ff

namespace opt
{
    class Evaluator;   // forward declaration

    class HessianBuilder
    {
       public:
        HessianBuilder()          = default;
        virtual ~HessianBuilder() = default;

        [[nodiscard]]
        virtual Hessian build(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        ) const = 0;
    };

    class ForceDifferenceHessianBuilder : public HessianBuilder
    {
       private:
        Pos _displacement;

       public:
        explicit ForceDifferenceHessianBuilder(const Pos &displacement);

        static void symmetrize(Hessian &hessian);

       protected:
        static void _restorePositions(
            molsys::SimulationBox    &simulationBox,
            const std::vector<Pos3D> &positions
        );

        [[nodiscard]]
        Pos _getDisplacement() const;
    };

    class CentralForceDifferenceHessianBuilder
        : public ForceDifferenceHessianBuilder
    {
       public:
        using ForceDifferenceHessianBuilder::ForceDifferenceHessianBuilder;

        [[nodiscard]]
        Hessian build(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        ) const override;
    };

    class ForwardForceDifferenceHessianBuilder
        : public ForceDifferenceHessianBuilder
    {
       public:
        using ForceDifferenceHessianBuilder::ForceDifferenceHessianBuilder;

        [[nodiscard]]
        Hessian build(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        ) const override;
    };

    class FivePointForceDifferenceHessianBuilder
        : public ForceDifferenceHessianBuilder
    {
       public:
        using ForceDifferenceHessianBuilder::ForceDifferenceHessianBuilder;

        [[nodiscard]]
        Hessian build(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        ) const override;
    };

    class AnalyticHessianBuilder : public HessianBuilder
    {
       public:
        [[nodiscard]]
        Hessian build(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        ) const override;
    };

    [[nodiscard]]
    std::shared_ptr<HessianBuilder> makeHessianBuilder(
        HessianBuilderType builder,
        const Pos         &displacement
    );

}   // namespace opt

#endif   // OPT__EVALUATOR__HESSIAN_BUILDER_HPP
