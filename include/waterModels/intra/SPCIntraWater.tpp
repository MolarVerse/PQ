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

#ifndef WATER_MODELS__INTRA__SPC_INTRA_WATER_TPP
#define WATER_MODELS__INTRA__SPC_INTRA_WATER_TPP

#include <cmath>

#include "SPCIntraWater.hpp"
#include "degenerateGeometry.hpp"
#include "globalTimer.hpp"
#include "hybridSettings.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"

namespace waterModel
{

    /**
     * @brief Calculate intramolecular SPC water interactions for all water
     * molecules.
     *
     * @details For each water molecule, computes:
     * - Two O-H bond energies and forces using a harmonic potential.
     * - One H-O-H angle energy and force using a harmonic potential.
     * - Applies periodic boundary conditions to bond vectors.
     * - Accumulates bond energy, angle energy, and virial contributions.
     * - Handles hybrid-zone smoothing factors if applicable.
     *
     * @param simulationBox The simulation box containing water molecules and
     * PBC settings.
     * @param physicalData The physical data container to accumulate energies
     * and virial.
     *
     * @tparam Derived The derived SPC water model class providing equilibrium
     * distances, angles, and force constants.
     *
     * @note Inactive molecules are skipped.
     */
    inline void SPCIntraWater::calculate(
        molsys::SimulationBox&      simulationBox,
        physicalData::PhysicalData& physicalData
    )
    {
        auto _ =
            scopedTimer(TimerId::WaterIntraPotential, "Calculate Potential");

        const auto eqOHDistance = getEqOHDistance();
        const auto eqHOHAngle   = getEqHOHAngle();
        const auto kOHBond      = getForceConstantOHBond();
        const auto kHOHAngle    = getForceConstantHOHAngle();

        for (auto water : simulationBox.getWaterTypeMolViews())
        {
            auto& oxygen    = water.get_atoms(MolecularAtomIndex{0});
            auto& hydrogen1 = water.get_atoms(MolecularAtomIndex{1});
            auto& hydrogen2 = water.get_atoms(MolecularAtomIndex{2});

            const auto posO  = oxygen.get_position();
            const auto posH1 = hydrogen1.get_position();
            const auto posH2 = hydrogen2.get_position();

            auto dOH1 = posO - posH1;

            simulationBox.applyPBC(dOH1);

            const auto distOH1 = norm(dOH1);
            checkNonDegenerate(distOH1, "O-H1 distance");

            const auto deltaDistanceOH1 = distOH1 - eqOHDistance;

            auto forceMagnitudeOH1 = -kOHBond * deltaDistanceOH1;

            physicalData.addBondEnergy(
                -forceMagnitudeOH1 * deltaDistanceOH1 / 2.0
            );

            const auto forceOH1 = forceMagnitudeOH1 * dOH1 / distOH1;
            oxygen.add_force(forceOH1);
            hydrogen1.add_force(-forceOH1);

            auto dOH2 = (posO - posH2);

            simulationBox.applyPBC(dOH2);

            const auto distOH2 = norm(dOH2);
            checkNonDegenerate(distOH2, "O-H2 distance");

            const auto deltaDistanceOH2 = distOH2 - eqOHDistance;

            auto forceMagnitudeOH2 = -kOHBond * deltaDistanceOH2;

            physicalData.addBondEnergy(
                -forceMagnitudeOH2 * deltaDistanceOH2 / 2.0
            );

            const auto forceOH2 = forceMagnitudeOH2 * dOH2 / distOH2;
            oxygen.add_force(forceOH2);
            hydrogen2.add_force(-forceOH2);

            using enum molsys::HybridZone;
            using enum SmoothingMethod;

            Quantity   smF       = 0.0;
            const auto smoothing = _getHybridSettings().get_smoothing();

            if (smoothing == HOTSPOT &&
                water.get_molInfo()->get_hybridZone() == SMOOTHING)
                smF = water.get_molInfo()->getSmoothingFactor();

            physicalData.addVirial(tensorProduct(dOH1, forceOH1) * (1 - smF));
            physicalData.addVirial(tensorProduct(dOH2, forceOH2) * (1 - smF));

            const auto alpha      = angle(dOH1, dOH2);
            const auto deltaAngle = alpha - eqHOHAngle;

            auto forceMagnitudeAngle = -kHOHAngle * deltaAngle;

            physicalData.addAngleEnergy(
                -forceMagnitudeAngle * deltaAngle / 2.0
            );

            const auto normalDistance = distOH1 * distOH2 * mstd::sin(alpha);
            checkNonDegenerate(
                distOH1 * distOH2 * mstd::sin(alpha),
                "sine of the H-O-H angle times both O-H distances (an angle of "
                "0, both hydrogens on the same ray from the oxygen)"
            );

            const auto normalPosition = cross(dOH2, dOH1) / normalDistance;

            // dα/dr for the two hydrogens: the angle changes by rad per length
            const auto gradientH1 =
                (cross(dOH1, normalPosition) / (distOH1 * distOH1)) *
                mstd::units::rad;
            const auto gradientH2 =
                (cross(normalPosition, dOH2) / (distOH2 * distOH2)) *
                mstd::units::rad;

            // forceMagnitudeAngle = -dE/dα in kcal/mol/rad, so kcal/mol/Å
            const auto forceH1 = forceMagnitudeAngle * gradientH1;
            const auto forceH2 = forceMagnitudeAngle * gradientH2;

            hydrogen1.add_force(forceH1);
            hydrogen2.add_force(forceH2);
            oxygen.add_force(-(forceH1 + forceH2));
        }
    }

}   // namespace waterModel

#endif   //  WATER_MODELS__INTRA__SPC_INTRA_WATER_TPP
