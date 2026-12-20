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

#include "interWater.hpp"
#include "interWaterKernels.tpp"
#include "physicalData.hpp"
#include "potential.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"

namespace waterModel
{

    /**
     * @brief Evaluate intermolecular water interactions by brute force.
     *
     * @details Iterates over all active water-molecule pairs, accumulates
     * Coulomb and non-Coulomb contributions, and adds forces directly to the
     * atoms.
     */
    void InterWaterStrategyBruteForce::calculate(
        const InterWaterState                        &state,
        molsys::SimulationBox                        &simulationBox,
        physicalData::PhysicalData                   &physicalData,
        const std::shared_ptr<pot::CoulombPotential> &coulPot,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings &potentialSettings
    )
    {
        const auto &box = *simulationBox.get_box();

        const auto rCut        = potentialSettings.get_coulombRadiusCutoff();
        const auto rCutSquared = rCut * rCut;

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        size_t idxI = 0;
        for (auto water1 : simulationBox.getWaterTypeMolViews())
        {
            size_t idxJ = 0;
            for (auto water2 : simulationBox.getWaterTypeMolViews())
            {
                // avoid double counting and self interaction
                if (idxJ >= idxI)
                    break;

                auto &oxygen1   = water1.get_atoms(MolecularAtomIndex{0});
                auto &oxygen2   = water2.get_atoms(MolecularAtomIndex{0});
                auto &hydrogen1 = water1.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen2 = water1.get_atoms(MolecularAtomIndex{2});
                auto &hydrogen3 = water2.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen4 = water2.get_atoms(MolecularAtomIndex{2});

                const auto singleInteraction =
                    [&](auto &atomA, auto &atomB, const auto &nonCoulPairPtr)
                {
                    if (nonCoulPairPtr)
                    {
                        calculateSingleInteraction<
                            pot::MMChargeTag,
                            pot::MMChargeTag>(
                            atomA,
                            atomB,
                            coulPot,
                            rCutSquared,
                            box,
                            *nonCoulPairPtr,
                            totalCoulombEnergy,
                            totalNonCoulombEnergy
                        );
                    }
                };

                // O-O interaction
                singleInteraction(oxygen1, oxygen2, state.nonCoulombPairOO);

                // O-H interactions
                singleInteraction(oxygen1, hydrogen3, state.nonCoulombPairOH);
                singleInteraction(oxygen1, hydrogen4, state.nonCoulombPairOH);
                singleInteraction(hydrogen1, oxygen2, state.nonCoulombPairOH);
                singleInteraction(hydrogen2, oxygen2, state.nonCoulombPairOH);

                // H-H interactions
                singleInteraction(hydrogen1, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen1, hydrogen4, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen4, state.nonCoulombPairHH);

                ++idxJ;
            }
            ++idxI;
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief Compute core-to-outer Coulomb interactions by brute force.
     *
     * @param simulationBox Simulation box containing molecules.
     * @param physicalData Physical data to store energy results.
     * @param coulombPotential Coulomb potential evaluator.
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void InterWaterStrategyBruteForce::calculateCoreToOuterForces(
        const InterWaterState & /*state*/,
        molsys::SimulationBox                        &simulationBox,
        physicalData::PhysicalData                   &physicalData,
        const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings &potentialSettings
    )
    {
        const auto &box = *simulationBox.get_box();

        const auto rCut        = potentialSettings.get_coulombRadiusCutoff();
        const auto rCutSquared = rCut * rCut;

        auto totalCoulombEnergy = EnergyPerMol::zero();

        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});

        for (auto water1 :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::CORE))
        {
            if (water1.get_molInfo()->get_moltype() != waterTypeValue)
                continue;

            for (auto water2 : simulationBox.getActiveMolViews())
            {
                if (water2.get_molInfo()->get_moltype() != waterTypeValue)
                    continue;

                auto &oxygen1   = water1.get_atoms(MolecularAtomIndex{0});
                auto &oxygen2   = water2.get_atoms(MolecularAtomIndex{0});
                auto &hydrogen1 = water1.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen2 = water1.get_atoms(MolecularAtomIndex{2});
                auto &hydrogen3 = water2.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen4 = water2.get_atoms(MolecularAtomIndex{2});

                const auto singleCoulombInteraction =
                    [&](auto &atomA, auto &atomB)
                {
                    calculateSingleCoulombInteraction<
                        pot::QMChargeTag,
                        pot::MMChargeTag>(
                        atomA,
                        atomB,
                        coulombPotential,
                        rCutSquared,
                        box,
                        totalCoulombEnergy
                    );
                };

                // O-O interaction
                singleCoulombInteraction(oxygen1, oxygen2);

                // O-H interactions
                singleCoulombInteraction(oxygen1, hydrogen3);
                singleCoulombInteraction(oxygen1, hydrogen4);
                singleCoulombInteraction(hydrogen1, oxygen2);
                singleCoulombInteraction(hydrogen2, oxygen2);

                // H-H interactions
                singleCoulombInteraction(hydrogen1, hydrogen3);
                singleCoulombInteraction(hydrogen1, hydrogen4);
                singleCoulombInteraction(hydrogen2, hydrogen3);
                singleCoulombInteraction(hydrogen2, hydrogen4);
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
    }

    /**
     * @brief Compute layer-to-outer Coulomb and non-Coulomb interactions.
     *
     * @param state Inter-water parameters.
     * @param simulationBox Simulation box containing molecules.
     * @param physicalData Physical data to store energy results.
     * @param coulombPotential Coulomb potential evaluator.
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void InterWaterStrategyBruteForce::calculateLayerToOuterForces(
        const InterWaterState                        &state,
        molsys::SimulationBox                        &simulationBox,
        physicalData::PhysicalData                   &physicalData,
        const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings &potentialSettings
    )
    {
        const auto &box = *simulationBox.get_box();

        const auto rCut        = potentialSettings.get_coulombRadiusCutoff();
        const auto rCutSquared = rCut * rCut;

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});

        for (auto water1 : simulationBox.getInactiveMolViews())
        {
            if (water1.get_molInfo()->get_hybridZone() ==
                molsys::HybridZone::CORE)
                continue;

            if (water1.get_molInfo()->get_moltype() != waterTypeValue)
                continue;

            for (auto water2 : simulationBox.getActiveMolViews())
            {
                if (water2.get_molInfo()->get_moltype() != waterTypeValue)
                    continue;

                const auto singleInteraction =
                    [&](auto &atomA, auto &atomB, const auto &nonCoulPairPtr)
                {
                    if (nonCoulPairPtr)
                    {
                        calculateSingleInteraction<
                            pot::QMChargeTag,
                            pot::MMChargeTag>(
                            atomA,
                            atomB,
                            coulombPotential,
                            rCutSquared,
                            box,
                            *nonCoulPairPtr,
                            totalCoulombEnergy,
                            totalNonCoulombEnergy
                        );
                    }
                };

                auto &oxygen1   = water1.get_atoms(MolecularAtomIndex{0});
                auto &oxygen2   = water2.get_atoms(MolecularAtomIndex{0});
                auto &hydrogen1 = water1.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen2 = water1.get_atoms(MolecularAtomIndex{2});
                auto &hydrogen3 = water2.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen4 = water2.get_atoms(MolecularAtomIndex{2});

                // O-O interaction
                singleInteraction(oxygen1, oxygen2, state.nonCoulombPairOO);

                // O-H interactions
                singleInteraction(oxygen1, hydrogen3, state.nonCoulombPairOH);
                singleInteraction(oxygen1, hydrogen4, state.nonCoulombPairOH);
                singleInteraction(hydrogen1, oxygen2, state.nonCoulombPairOH);
                singleInteraction(hydrogen2, oxygen2, state.nonCoulombPairOH);

                // H-H interactions
                singleInteraction(hydrogen1, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen1, hydrogen4, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen4, state.nonCoulombPairHH);
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief Compute outer-to-outer interactions by brute force.
     *
     * @param state Inter-water parameters.
     * @param simulationBox Simulation box containing molecules.
     * @param physicalData Physical data to store energy results.
     * @param coulombPotential Coulomb potential evaluator.
     * @param cellList Cell list structure (unused).
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void InterWaterStrategyBruteForce::calculateOuterToOuterForces(
        const InterWaterState                        &state,
        molsys::SimulationBox                        &simulationBox,
        physicalData::PhysicalData                   &physicalData,
        const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
        const molsys::CellList                       &cellList,
        const PotentialSettings                      &potentialSettings
    )
    {
        calculate(
            state,
            simulationBox,
            physicalData,
            coulombPotential,
            cellList,
            potentialSettings
        );
    }

    /**
     * @brief Compute smoothing-zone interactions against MM molecules.
     *
     * @param state Inter-water parameters.
     * @param simulationBox Simulation box containing molecules.
     * @param physicalData Physical data to store energy results.
     * @param coulombPotential Coulomb potential evaluator.
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void InterWaterStrategyBruteForce::calculateHotspotSmoothingMMForces(
        const InterWaterState                        &state,
        molsys::SimulationBox                        &simulationBox,
        physicalData::PhysicalData                   &physicalData,
        const std::shared_ptr<pot::CoulombPotential> &coulombPotential,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings &potentialSettings
    )
    {
        const auto &box = *simulationBox.get_box();

        const auto rCut        = potentialSettings.get_coulombRadiusCutoff();
        const auto rCutSquared = rCut * rCut;

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});

        for (auto water1 :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::SMOOTHING))
        {
            if (water1.get_molInfo()->get_moltype() != waterTypeValue)
                continue;

            for (auto water2 : simulationBox.getMolViewsOutsideZone(
                     molsys::HybridZone::SMOOTHING
                 ))
            {
                if (water2.get_molInfo()->get_moltype() != waterTypeValue)
                    continue;

                auto &oxygen1   = water1.get_atoms(MolecularAtomIndex{0});
                auto &oxygen2   = water2.get_atoms(MolecularAtomIndex{0});
                auto &hydrogen1 = water1.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen2 = water1.get_atoms(MolecularAtomIndex{2});
                auto &hydrogen3 = water2.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen4 = water2.get_atoms(MolecularAtomIndex{2});

                const auto singleInteraction =
                    [&](auto &atomA, auto &atomB, const auto &nonCoulPairPtr)
                {
                    if (nonCoulPairPtr)
                    {
                        calculateSingleInteraction<
                            pot::MMChargeTag,
                            pot::QMChargeTag>(
                            atomA,
                            atomB,
                            coulombPotential,
                            rCutSquared,
                            box,
                            *nonCoulPairPtr,
                            totalCoulombEnergy,
                            totalNonCoulombEnergy
                        );
                    }
                };

                // O-O interaction
                singleInteraction(oxygen1, oxygen2, state.nonCoulombPairOO);

                // O-H interactions
                singleInteraction(oxygen1, hydrogen3, state.nonCoulombPairOH);
                singleInteraction(oxygen1, hydrogen4, state.nonCoulombPairOH);
                singleInteraction(hydrogen1, oxygen2, state.nonCoulombPairOH);
                singleInteraction(hydrogen2, oxygen2, state.nonCoulombPairOH);

                // H-H interactions
                singleInteraction(hydrogen1, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen1, hydrogen4, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen3, state.nonCoulombPairHH);
                singleInteraction(hydrogen2, hydrogen4, state.nonCoulombPairHH);
            }
        }

        size_t idxI = 0;
        for (auto water1 :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::SMOOTHING))
        {
            if (water1.get_molInfo()->get_moltype() != waterTypeValue)
            {
                ++idxI;
                continue;
            }

            size_t idxJ = 0;
            for (auto water2 : simulationBox.getMolViewsInsideZone(
                     molsys::HybridZone::SMOOTHING
                 ))
            {
                if (water2.get_molInfo()->get_moltype() != waterTypeValue)
                {
                    ++idxJ;
                    continue;
                }

                if (idxI == idxJ)
                {
                    ++idxJ;
                    continue;
                }

                const auto singleInteractionOneWay =
                    [&](auto &atomA, auto &atomB, const auto &nonCoulPairPtr)
                {
                    if (nonCoulPairPtr)
                    {
                        calculateSingleInteractionOneWay<
                            pot::MMChargeTag,
                            pot::QMChargeTag>(
                            atomA,
                            atomB,
                            coulombPotential,
                            rCutSquared,
                            box,
                            *nonCoulPairPtr,
                            totalCoulombEnergy,
                            totalNonCoulombEnergy
                        );
                    }
                };

                auto &oxygen1   = water1.get_atoms(MolecularAtomIndex{0});
                auto &oxygen2   = water2.get_atoms(MolecularAtomIndex{0});
                auto &hydrogen1 = water1.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen2 = water1.get_atoms(MolecularAtomIndex{2});
                auto &hydrogen3 = water2.get_atoms(MolecularAtomIndex{1});
                auto &hydrogen4 = water2.get_atoms(MolecularAtomIndex{2});

                // O-O interaction
                singleInteractionOneWay(
                    oxygen1,
                    oxygen2,
                    state.nonCoulombPairOO
                );

                // O-H interactions
                singleInteractionOneWay(
                    oxygen1,
                    hydrogen3,
                    state.nonCoulombPairOH
                );
                singleInteractionOneWay(
                    oxygen1,
                    hydrogen4,
                    state.nonCoulombPairOH
                );
                singleInteractionOneWay(
                    hydrogen1,
                    oxygen2,
                    state.nonCoulombPairOH
                );
                singleInteractionOneWay(
                    hydrogen2,
                    oxygen2,
                    state.nonCoulombPairOH
                );

                // H-H interactions
                singleInteractionOneWay(
                    hydrogen1,
                    hydrogen3,
                    state.nonCoulombPairHH
                );
                singleInteractionOneWay(
                    hydrogen1,
                    hydrogen4,
                    state.nonCoulombPairHH
                );
                singleInteractionOneWay(
                    hydrogen2,
                    hydrogen3,
                    state.nonCoulombPairHH
                );
                singleInteractionOneWay(
                    hydrogen2,
                    hydrogen4,
                    state.nonCoulombPairHH
                );

                ++idxJ;
            }
            ++idxI;
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

}   // namespace waterModel
