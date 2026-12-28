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

#include "potentialBruteForce.hpp"

#include <cstddef>
#include <mstd/debugging.hpp>

#include "globalTimer.hpp"
#include "molecule.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "waterModelSettings.hpp"

namespace pot
{

    /**
     * @brief Destroy the Potential Brute Force:: Potential Brute Force object
     *
     */
    PotentialBruteForce::~PotentialBruteForce() = default;

    /**
     * @brief calculates forces, coulombic and non-coulombic energy for brute
     * force routine
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param waterModelSettings water model settings used to identify water
     * molecules in the interactions
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialBruteForce::calculateForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList & /*cellList*/,
        const WaterModelSettings &waterModelSettings,
        const PotentialSettings  &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBonded");

        const auto box = simulationBox.get_box();
        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});
        const auto isWaterInterModelSet =
            waterModelSettings.isInterWaterModelSetAndNotNone();

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        size_t idxI = 0;
        for (auto mol1 : simulationBox.getActiveMolViews())
        {
            const auto isMol1Water =
                mol1.get_molInfo()->get_moltype() == waterTypeValue;

            size_t idxJ = 0;
            for (auto mol2 : simulationBox.getActiveMolViews())
            {
                MSTD_HOT_PATH;

                // avoid double counting and self interaction
                if (idxJ >= idxI)
                    break;

                if (isWaterInterModelSet && isMol1Water &&
                    mol2.get_molInfo()->get_moltype() == waterTypeValue)
                {
                    ++idxJ;
                    continue;
                }

                for (auto &atom1 : mol1.get_atoms())
                {
                    for (auto &atom2 : mol2.get_atoms())
                    {
                        const auto [coulombEnergy, nonCoulombEnergy] =
                            calculateSingleInteraction<
                                MMChargeTag,
                                MMChargeTag>(
                                *box,
                                *mol1.get_molInfo(),
                                *mol2.get_molInfo(),
                                atom1,
                                atom2,
                                potentialSettings.get_coulombConfig()
                            );

                        totalCoulombEnergy    += coulombEnergy;
                        totalNonCoulombEnergy += nonCoulombEnergy;
                    }
                }
                ++idxJ;
            }
            ++idxI;
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief calculates Coulomb forces between core zone molecules and all
     * MM molecules
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param waterModelSettings water model settings used to identify water
     * molecules in the interactions
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialBruteForce::calculateCoreToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList & /*cellList*/,
        const WaterModelSettings &waterModelSettings,
        const PotentialSettings  &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedCoreToOuter");

        const auto box = simulationBox.get_box();

        auto totalCoulombEnergy = EnergyPerMol::zero();

        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});
        const auto isWaterInterModelSet =
            waterModelSettings.isInterWaterModelSetAndNotNone();

        for (auto mol1 :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::CORE))
        {
            const auto isMol1Water =
                mol1.get_molInfo()->get_moltype() == waterTypeValue;

            for (auto mol2 : simulationBox.getActiveMolViews())
            {
                MSTD_HOT_PATH;

                if (isWaterInterModelSet && isMol1Water &&
                    mol2.get_molInfo()->get_moltype() == waterTypeValue)
                    continue;

                for (auto &atom1 : mol1.get_atoms())
                {
                    for (auto &atom2 : mol2.get_atoms())
                    {
                        totalCoulombEnergy += calculateSingleCoulombInteraction<
                            QMChargeTag,
                            MMChargeTag>(
                            *box,
                            atom1,
                            atom2,
                            potentialSettings.get_coulombConfig()
                        );
                    }
                }
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
    }

    /**
     * @brief calculates forces between layer and outer molecules
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param waterModelSettings water model settings used to identify water
     * molecules in the interactions
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialBruteForce::calculateLayerToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList & /*cellList*/,
        const WaterModelSettings &waterModelSettings,
        const PotentialSettings  &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedLayerToOuter");

        const auto box = simulationBox.get_box();
        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});
        const auto isWaterInterModelSet =
            waterModelSettings.isInterWaterModelSetAndNotNone();

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        for (auto mol1 : simulationBox.getInactiveMolViews())
        {
            if (mol1.get_molInfo()->get_hybridZone() ==
                molsys::HybridZone::CORE)
                continue;

            const auto isMol1Water =
                mol1.get_molInfo()->get_moltype() == waterTypeValue;

            for (auto mol2 : simulationBox.getActiveMolViews())
            {
                MSTD_HOT_PATH;

                if (isWaterInterModelSet && isMol1Water &&
                    mol2.get_molInfo()->get_moltype() == waterTypeValue)
                    continue;

                for (auto &atom1 : mol1.get_atoms())
                {
                    for (auto &atom2 : mol2.get_atoms())
                    {
                        const auto [coulombEnergy, nonCoulombEnergy] =
                            calculateSingleInteraction<
                                QMChargeTag,
                                MMChargeTag>(
                                *box,
                                *mol1.get_molInfo(),
                                *mol2.get_molInfo(),
                                atom1,
                                atom2,
                                potentialSettings.get_coulombConfig()
                            );

                        totalCoulombEnergy    += coulombEnergy;
                        totalNonCoulombEnergy += nonCoulombEnergy;
                    }
                }
            }
        }
        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief calculates forces between outer-zone molecules
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param cellList cell list containing spatial decomposition of the system
     * (unused in brute force approach)
     * @param waterModelSettings water model settings used to identify water
     * molecules in the interactions
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialBruteForce::calculateOuterToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings   &waterModelSettings,
        const PotentialSettings    &potentialSettings
    )
    {
        calculateForces(
            simulationBox,
            physicalData,
            cellList,
            waterModelSettings,
            potentialSettings
        );
    }

    /**
     * @brief calculates forces between smoothing-zone molecules and all others
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param waterModelSettings water model settings used to identify water
     * molecules in the interactions
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialBruteForce::calculateHotspotSmoothingMMForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList & /*cellList*/,
        const WaterModelSettings &waterModelSettings,
        const PotentialSettings  &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedSmoothingMM");

        const auto box = simulationBox.get_box();
        const auto waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});
        const auto isWaterInterModelSet =
            waterModelSettings.isInterWaterModelSetAndNotNone();

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        using enum molsys::HybridZone;
        for (auto mol1 : simulationBox.getMolViewsInsideZone(SMOOTHING))
        {
            const auto isMol1Water =
                mol1.get_molInfo()->get_moltype() == waterTypeValue;

            for (auto mol2 : simulationBox.getMolViewsOutsideZone(SMOOTHING))
            {
                MSTD_HOT_PATH;

                if (isWaterInterModelSet && isMol1Water &&
                    mol2.get_molInfo()->get_moltype() == waterTypeValue)
                    continue;

                const auto isMol2Core = mol2.get_molInfo()->get_hybridZone() ==
                                        molsys::HybridZone::CORE;

                // SMOOTHING-CORE interaction: evaluate Coulomb term only
                if (isMol2Core)
                {
                    for (auto &atom1 : mol1.get_atoms())
                    {
                        for (auto &atom2 : mol2.get_atoms())
                        {
                            totalCoulombEnergy +=
                                calculateSingleCoulombInteractionOneWay<
                                    MMChargeTag,
                                    QMChargeTag>(
                                    *box,
                                    atom1,
                                    atom2,
                                    potentialSettings.get_coulombConfig()
                                );
                        }
                    }
                    // SMOOTHING-nonCORE: evaluate full interaction
                }
                else
                {
                    for (auto &atom1 : mol1.get_atoms())
                    {
                        for (auto &atom2 : mol2.get_atoms())
                        {
                            const auto [coulombEnergy, nonCoulombEnergy] =
                                calculateSingleInteractionOneWay<
                                    MMChargeTag,
                                    QMChargeTag>(
                                    *box,
                                    *mol1.get_molInfo(),
                                    *mol2.get_molInfo(),
                                    atom1,
                                    atom2,
                                    potentialSettings.get_coulombConfig()
                                );

                            totalCoulombEnergy    += coulombEnergy;
                            totalNonCoulombEnergy += nonCoulombEnergy;
                        }
                    }
                }
            }
        }

        size_t idxI = 0;
        for (auto mol1 : simulationBox.getMolViewsInsideZone(SMOOTHING))
        {
            const auto isMol1Water =
                mol1.get_molInfo()->get_moltype() == waterTypeValue;

            size_t idxJ = 0;
            for (auto mol2 : simulationBox.getMolViewsInsideZone(SMOOTHING))
            {
                MSTD_HOT_PATH;

                if (idxI == idxJ)
                {
                    ++idxJ;
                    continue;
                }

                if (isWaterInterModelSet && isMol1Water &&
                    mol2.get_molInfo()->get_moltype() == waterTypeValue)
                {
                    ++idxJ;
                    continue;
                }

                for (auto &atom1 : mol1.get_atoms())
                {
                    for (auto &atom2 : mol2.get_atoms())
                    {
                        const auto [coulombEnergy, nonCoulombEnergy] =
                            calculateSingleInteractionOneWay<
                                MMChargeTag,
                                QMChargeTag>(
                                *box,
                                *mol1.get_molInfo(),
                                *mol2.get_molInfo(),
                                atom1,
                                atom2,
                                potentialSettings.get_coulombConfig()
                            );
                        totalCoulombEnergy    += coulombEnergy;
                        totalNonCoulombEnergy += nonCoulombEnergy;
                    }
                }
                ++idxJ;
            }
            ++idxI;
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief clone the potential
     *
     * @return std::shared_ptr<PotentialBruteForce>
     */
    std::shared_ptr<Potential> PotentialBruteForce::clone() const
    {
        return std::make_shared<PotentialBruteForce>(*this);
    }

}   // namespace pot
