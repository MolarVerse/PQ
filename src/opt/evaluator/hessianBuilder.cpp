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

#include "hessianBuilder.hpp"

#include <memory>
#include <utility>

#include "atom.hpp"
#include "celllist.hpp"
#include "enums/hessian.hpp"
#include "evaluator.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "interrupt.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"

namespace opt
{

    namespace
    {
        /**
         * @brief displace a specific coordinate of the simulation box
         *
         * @param simulationBox
         * @param coordinateIndex
         * @param displacement
         */
        void displaceCoordinate(
            molsys::SimulationBox &simulationBox,
            size_t                 coordinateIndex,
            const Pos             &displacement
        )
        {
            const auto atomIndex = GlobalAtomIndex{coordinateIndex / 3};
            const auto dimension = coordinateIndex % 3;

            auto position = simulationBox.get_atoms(atomIndex).get_position();
            position[dimension] += displacement;

            simulationBox.get_atoms(atomIndex).set_position(position);
        }

        /**
         * @brief Construct a new Central Force Difference Hessian Builder::
         * Central Force Difference Hessian Builder object
         *
         * @param displacement
         */
        [[nodiscard]]
        std::vector<Force> evaluateForces(
            Evaluator                      &evaluator,
            molsys::SimulationBox          &simulationBox,
            physicalData::PhysicalData     &physicalData,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            const pot::Potential           &potential,
            size_t                          coordinateIndex,
            const Pos                      &displacement,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        )
        {
            utilities::throwIfInterrupted();

            displaceCoordinate(simulationBox, coordinateIndex, displacement);
            evaluator.evaluate(
                physicalData,
                simulationBox,
                intraNonBonded,
                potential,
                cellList,
                forceField
            );
            const auto forces = simulationBox.flattenForces();
            displaceCoordinate(simulationBox, coordinateIndex, -displacement);

            return forces;
        }
    }   // namespace

    /**
     * @brief Construct a new Force Difference Hessian Builder:: Force
     * Difference Hessian Builder object
     *
     * @param displacement
     */
    ForceDifferenceHessianBuilder::ForceDifferenceHessianBuilder(
        const Pos &displacement
    )
        : _displacement(displacement)
    {
    }

    /**
     * @brief restore the original positions of the atoms in the simulation box
     *
     * @param simulationBox
     * @param positions
     */
    void ForceDifferenceHessianBuilder::_restorePositions(
        molsys::SimulationBox    &simulationBox,
        const std::vector<Pos3D> &positions
    )
    {
        for (GlobalAtomIndex atomIndex{0}; atomIndex < positions.size();
             ++atomIndex)
        {
            simulationBox.get_atoms(atomIndex).set_position(
                positions[atomIndex.get()]
            );
        }
    }

    /**
     * @brief symmetrize the Hessian matrix
     *
     * @param hessian
     */
    void ForceDifferenceHessianBuilder::symmetrize(Hessian &hessian)
    {
        for (size_t row = 0; row < hessian.size(); ++row)
        {
            for (size_t col = row + 1; col < hessian.size(); ++col)
            {
                const auto value =
                    0.5 * (hessian[row][col] + hessian[col][row]);
                hessian[row][col] = value;
                hessian[col][row] = value;
            }
        }
    }

    /**
     * @brief Construct a new Central Force Difference Hessian Builder:: Central
     * Force Difference Hessian Builder object
     *
     * @param evaluator
     * @param simulationBox
     * @param physicalData
     * @param intraNonBonded
     */
    Hessian CentralForceDifferenceHessianBuilder::build(
        Evaluator                      &evaluator,
        molsys::SimulationBox          &simulationBox,
        physicalData::PhysicalData     &physicalData,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        const pot::Potential           &potential,
        molsys::CellList               &cellList,
        ff::ForceField                 &forceField
    ) const
    {
        const auto numberOfCoordinates = 3 * simulationBox.getNumberOfAtoms();
        auto       hessian             = Hessian(
            numberOfCoordinates,
            std::vector<ForceConstant>(
                numberOfCoordinates,
                ForceConstant::zero()
            )
        );

        const auto originalPositions = simulationBox.getPositions();
        const auto displacement      = _getDisplacement();

        for (size_t col = 0; col < numberOfCoordinates; ++col)
        {
            const auto fPlus = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                displacement,
                cellList,
                forceField
            );
            const auto fMinus = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                -displacement,
                cellList,
                forceField
            );

            for (size_t row = 0; row < numberOfCoordinates; ++row)
                hessian[row][col] =
                    -(fPlus[row] - fMinus[row]) / (2.0 * displacement);

            _restorePositions(simulationBox, originalPositions);
        }

        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );
        symmetrize(hessian);

        return hessian;
    }

    /**
     * @brief Construct a new Forward Force Difference Hessian Builder:: Forward
     * Force Difference Hessian Builder object
     *
     * @param evaluator
     * @param simulationBox
     * @param physicalData
     * @param intraNonBonded The intra-non-bonded interactions to be considered
     * during the Hessian evaluation.
     */
    Hessian ForwardForceDifferenceHessianBuilder::build(
        Evaluator                      &evaluator,
        molsys::SimulationBox          &simulationBox,
        physicalData::PhysicalData     &physicalData,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        const pot::Potential           &potential,
        molsys::CellList               &cellList,
        ff::ForceField                 &forceField
    ) const
    {
        const auto numberOfCoordinates = 3 * simulationBox.getNumberOfAtoms();
        auto       hessian             = Hessian(
            numberOfCoordinates,
            std::vector<ForceConstant>(
                numberOfCoordinates,
                ForceConstant::zero()
            )
        );

        const auto originalPositions = simulationBox.getPositions();
        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );
        const auto forces0 = simulationBox.flattenForces();

        const auto displacement = _getDisplacement();

        for (size_t col = 0; col < numberOfCoordinates; ++col)
        {
            const auto fPlus = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                displacement,
                cellList,
                forceField
            );

            for (size_t row = 0; row < numberOfCoordinates; ++row)
                hessian[row][col] = -(fPlus[row] - forces0[row]) / displacement;

            _restorePositions(simulationBox, originalPositions);
        }

        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );
        symmetrize(hessian);

        return hessian;
    }

    /**
     * @brief Construct a new Five Point Force Difference Hessian Builder:: Five
     * Point Force Difference Hessian Builder object
     *
     * @param evaluator
     * @param simulationBox
     * @param physicalData
     * @param intraNonBonded The intra-non-bonded interactions to be considered
     * during the Hessian evaluation.
     */
    Hessian FivePointForceDifferenceHessianBuilder::build(
        Evaluator                      &evaluator,
        molsys::SimulationBox          &simulationBox,
        physicalData::PhysicalData     &physicalData,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        const pot::Potential           &potential,
        molsys::CellList               &cellList,
        ff::ForceField                 &forceField
    ) const
    {
        const auto numberOfCoordinates = 3 * simulationBox.getNumberOfAtoms();
        auto       hessian             = Hessian(
            numberOfCoordinates,
            std::vector<ForceConstant>(
                numberOfCoordinates,
                ForceConstant::zero()
            )
        );

        const auto originalPositions = simulationBox.getPositions();

        const auto displacement = _getDisplacement();

        for (size_t col = 0; col < numberOfCoordinates; ++col)
        {
            const auto fPlus = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                displacement,
                cellList,
                forceField
            );
            const auto fMinus = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                -displacement,
                cellList,
                forceField
            );
            const auto fPlus2 = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                2.0 * displacement,
                cellList,
                forceField
            );
            const auto fMinus2 = evaluateForces(
                evaluator,
                simulationBox,
                physicalData,
                intraNonBonded,
                potential,
                col,
                -2.0 * displacement,
                cellList,
                forceField
            );

            for (size_t row = 0; row < numberOfCoordinates; ++row)
            {
                const auto derivative = (-fPlus2[row] + 8.0 * fPlus[row] -
                                         8.0 * fMinus[row] + fMinus2[row]) /
                                        (12.0 * displacement);

                hessian[row][col] = -derivative;
            }

            _restorePositions(simulationBox, originalPositions);
        }

        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );
        symmetrize(hessian);

        return hessian;
    }

    /**
     * @brief Construct a new Analytic Hessian Builder:: Analytic Hessian
     * Builder object
     */
    Hessian AnalyticHessianBuilder::build(
        Evaluator &evaluator,
        molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        intraNonBonded::IntraNonBonded & /*intraNonBonded*/,
        const pot::Potential & /*potential*/,
        molsys::CellList & /*cellList*/,
        ff::ForceField & /*forceField*/
    ) const
    {
        if (!evaluator.supportsAnalyticHessian())
            throw exc::UserInputException(
                "The selected evaluator does not support analytic Hessians."
            );

        auto hessian = evaluator.calculateAnalyticHessian();
        ForceDifferenceHessianBuilder::symmetrize(hessian);

        return hessian;
    }

    /**
     * @brief factory function to create a HessianBuilder object based on the
     * settings::HessianBuilderType
     *
     * @param builder
     * @param displacement
     * @return std::unique_ptr<HessianBuilder>
     */
    std::unique_ptr<HessianBuilder> makeHessianBuilder(
        HessianBuilderType builder,
        const Pos         &displacement
    )
    {
        switch (builder)
        {
            using enum HessianBuilderType;

            case CENTRAL:
                return std::make_unique<CentralForceDifferenceHessianBuilder>(
                    displacement
                );
            case FORWARD:
                return std::make_unique<ForwardForceDifferenceHessianBuilder>(
                    displacement
                );
            case FIVE_POINT:
                return std::make_unique<FivePointForceDifferenceHessianBuilder>(
                    displacement
                );
            case ANALYTIC: return std::make_unique<AnalyticHessianBuilder>();
        }

        std::unreachable();
    }

    /**
     * @brief Get the displacement used in the ForceDifferenceHessianBuilder
     *
     * @return Pos
     */
    Pos ForceDifferenceHessianBuilder::_getDisplacement() const
    {
        return _displacement;
    }

}   // namespace opt
