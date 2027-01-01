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

#include "potentialCellList.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cell.hpp"
#include "celllist.hpp"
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
     * @brief Destroy the Potential Cell List:: Potential Cell List object
     *
     */
    PotentialCellList::~PotentialCellList() = default;

    /**
     * @brief calculates forces, coulombic and non-coulombic energy for cell
     * list routine
     *
     * @details first loops over all possible combinations of molecules within
     * the same cell, then over all possible molecule combinations between
     * adjacent cells. For the second loop over different cells, it is necessary
     * to check if the two molecules are the same to avoid double counting. Due
     * to the cutoff criterion which is based on atoms a molecule can be found
     * in more than only one cell.
     *
     * @param simulationBox
     * @param physicalData
     * @param cellList
     * @param waterModelSettings Reference to the WaterModelSettings object used
     * to configure water model-specific parameters
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialCellList::calculateForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings   &waterModelSettings,
        const PotentialSettings    &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBonded");

        const auto &box = simulationBox.get_box();
        const auto  waterTypeValue =
            simulationBox.get_waterType().value_or(MolType{0});
        const auto isWaterInterModelSet =
            waterModelSettings.isInterWaterModelSetAndNotNone();

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        const auto isWaterPair =
            [waterTypeValue,
             isWaterInterModelSet](const auto *mol_i, const auto *mol_j) -> bool
        {
            if (!isWaterInterModelSet)
                return false;
            return mol_i->get_moltype() == waterTypeValue &&
                   mol_j->get_moltype() == waterTypeValue;
        };

        for (const auto &cell_i : cellList.getCells())
        {
            const auto nMols = cell_i.getNumberOfMolecules();

            for (size_t mol_i = 0; mol_i < nMols; ++mol_i)
            {
                auto *molecule_i = cell_i.getMolecule(mol_i);

                for (size_t mol_j = 0; mol_j < mol_i; ++mol_j)
                {
                    MSTD_HOT_PATH;

                    auto *molecule_j = cell_i.getMolecule(mol_j);

                    if (isWaterPair(molecule_i, molecule_j))
                        continue;

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (auto *atom_j : cell_i.getAtoms(mol_j))
                        {
                            const auto [coulombEnergy, nonCoulombEnergy] =
                                calculateSingleInteraction<
                                    MMChargeTag,
                                    MMChargeTag>(
                                    *box,
                                    *molecule_i,
                                    *molecule_j,
                                    *atom_i,
                                    *atom_j,
                                    potentialSettings.get_coulombConfig()
                                );

                            totalCoulombEnergy    += coulombEnergy;
                            totalNonCoulombEnergy += nonCoulombEnergy;
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto nMolsInCell_i = cell_i.getNumberOfMolecules();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto nMolsInCell_j = cell_j->getNumberOfMolecules();

                for (size_t mol_i = 0; mol_i < nMolsInCell_i; ++mol_i)
                {
                    auto *molecule_i = cell_i.getMolecule(mol_i);

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (size_t mol_j = 0; mol_j < nMolsInCell_j; ++mol_j)
                        {
                            auto *molecule_j = cell_j->getMolecule(mol_j);

                            if (isWaterPair(molecule_i, molecule_j))
                                continue;

                            if (molecule_i == molecule_j)
                                continue;

                            for (auto *atom_j : cell_j->getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteraction<
                                        MMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }
        physicalData.set_coulombEnergy(totalCoulombEnergy);
        physicalData.set_nonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief calculates Coulomb forces between core zone molecules and all MM
     * molecules using cell list optimization
     *
     * @details loops over all cells and calculates interactions between core
     * zone molecules and MM molecules within the same cell, then between core
     * zone molecules in one cell and MM molecules in neighboring cells. Uses
     * cell list structure for efficient neighbor searching.
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param cellList cell list structure for efficient neighbor searching
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialCellList::calculateCoreToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings & /*waterModelSettings*/,
        const PotentialSettings &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedCoreToOuter");

        const auto &box = simulationBox.get_box();
        const auto  isWaterMolecule =
            [](const std::vector<size_t> &waterMolecules,
               size_t                     molIndex) -> bool
        {
            return std::ranges::find(waterMolecules, molIndex) !=
                   waterMolecules.end();
        };

        auto totalCoulombEnergy = EnergyPerMol::zero();

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules = cell_i.getWaterMoleculeIndices();

            for (const auto mol_i : cell_i.getCoreMoleculeIndices())
            {
                MSTD_HOT_PATH;

                for (const auto mol_j : cell_i.getActiveMoleculeIndices())
                {
                    if (isWaterMolecule(waterMolecules, mol_i) &&
                        isWaterMolecule(waterMolecules, mol_j))
                        continue;

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (auto *atom_j : cell_i.getAtoms(mol_j))
                        {
                            totalCoulombEnergy +=
                                calculateSingleCoulombInteraction<
                                    QMChargeTag,
                                    MMChargeTag>(
                                    *box,
                                    *atom_i,
                                    *atom_j,
                                    potentialSettings.get_coulombConfig()
                                );
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_i.getCoreMoleculeIndices())
                {
                    for (const auto mol_j : cell_j->getActiveMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_i, mol_i) &&
                            isWaterMolecule(waterMolecules_j, mol_j))
                            continue;

                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_j->getAtoms(mol_j))
                            {
                                totalCoulombEnergy +=
                                    calculateSingleCoulombInteraction<
                                        QMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_j->getCoreMoleculeIndices())
                {
                    for (const auto mol_j : cell_i.getActiveMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_j, mol_i) &&
                            isWaterMolecule(waterMolecules_i, mol_j))
                            continue;

                        for (auto *atom_i : cell_j->getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_i.getAtoms(mol_j))
                            {
                                totalCoulombEnergy +=
                                    calculateSingleCoulombInteraction<
                                        QMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );
                            }
                        }
                    }
                }
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
    }

    /**
     * @brief calculates forces between layer and outer molecules using cell
     * list optimization
     *
     * @details loops over all cells and calculates interactions between MM
     * molecules and inactive molecules within the same cell, then between MM
     * molecules in one cell and inactive molecules in neighboring cells. Skips
     * interactions with core zone molecules. Uses cell list structure for
     * efficient neighbor searching.
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param cellList cell list structure for efficient neighbor searching
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialCellList::calculateLayerToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings & /*waterModelSettings*/,
        const PotentialSettings &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedLayerToOuter");

        const auto &box = simulationBox.get_box();
        const auto  isWaterMolecule =
            [](const std::vector<size_t> &waterMolecules,
               size_t                     molIndex) -> bool
        {
            return std::ranges::find(waterMolecules, molIndex) !=
                   waterMolecules.end();
        };

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules = cell_i.getWaterMoleculeIndices();

            for (const auto mol_i : cell_i.getInactiveNonCoreMoleculeIndices())
            {
                MSTD_HOT_PATH;

                auto *molecule_i = cell_i.getMolecule(mol_i);

                for (const auto mol_j : cell_i.getActiveMoleculeIndices())
                {
                    if (isWaterMolecule(waterMolecules, mol_i) &&
                        isWaterMolecule(waterMolecules, mol_j))
                        continue;

                    auto *molecule_j = cell_i.getMolecule(mol_j);

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (auto *atom_j : cell_i.getAtoms(mol_j))
                        {
                            const auto [coulombEnergy, nonCoulombEnergy] =
                                calculateSingleInteraction<
                                    QMChargeTag,
                                    MMChargeTag>(
                                    *box,
                                    *molecule_i,
                                    *molecule_j,
                                    *atom_i,
                                    *atom_j,
                                    potentialSettings.get_coulombConfig()
                                );

                            totalCoulombEnergy    += coulombEnergy;
                            totalNonCoulombEnergy += nonCoulombEnergy;
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i :
                     cell_i.getInactiveNonCoreMoleculeIndices())
                {
                    auto *molecule_i = cell_i.getMolecule(mol_i);

                    for (const auto mol_j : cell_j->getActiveMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_i, mol_i) &&
                            isWaterMolecule(waterMolecules_j, mol_j))
                            continue;

                        auto *molecule_j = cell_j->getMolecule(mol_j);

                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_j->getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteraction<
                                        QMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i :
                     cell_j->getInactiveNonCoreMoleculeIndices())
                {
                    auto *molecule_i = cell_j->getMolecule(mol_i);

                    for (const auto mol_j : cell_i.getActiveMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_j, mol_i) &&
                            isWaterMolecule(waterMolecules_i, mol_j))
                            continue;

                        auto *molecule_j = cell_i.getMolecule(mol_j);

                        for (auto *atom_i : cell_j->getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_i.getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteraction<
                                        QMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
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
     * @param cellList cell list containing outer-zone molecules
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialCellList::calculateOuterToOuterForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings & /*waterModelSettings*/,
        const PotentialSettings &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedOuterToOuter");

        const auto &box = simulationBox.get_box();
        const auto  isWaterMolecule =
            [](const std::vector<size_t> &waterMolecules,
               size_t                     molIndex) -> bool
        {
            return std::ranges::find(waterMolecules, molIndex) !=
                   waterMolecules.end();
        };

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules = cell_i.getWaterMoleculeIndices();

            for (const auto mol_i : cell_i.getActiveMoleculeIndices())
            {
                MSTD_HOT_PATH;

                auto *molecule_i = cell_i.getMolecule(mol_i);

                for (const auto mol_j : cell_i.getActiveMoleculeIndices())
                {
                    if (mol_j >= mol_i)
                        break;

                    if (isWaterMolecule(waterMolecules, mol_i) &&
                        isWaterMolecule(waterMolecules, mol_j))
                        continue;

                    auto *molecule_j = cell_i.getMolecule(mol_j);

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (auto *atom_j : cell_i.getAtoms(mol_j))
                        {
                            const auto [coulombEnergy, nonCoulombEnergy] =
                                calculateSingleInteraction<
                                    MMChargeTag,
                                    MMChargeTag>(
                                    *box,
                                    *molecule_i,
                                    *molecule_j,
                                    *atom_i,
                                    *atom_j,
                                    potentialSettings.get_coulombConfig()
                                );

                            totalCoulombEnergy    += coulombEnergy;
                            totalNonCoulombEnergy += nonCoulombEnergy;
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_i.getActiveMoleculeIndices())
                {
                    auto *molecule_i = cell_i.getMolecule(mol_i);

                    for (const auto mol_j : cell_j->getActiveMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_i, mol_i) &&
                            isWaterMolecule(waterMolecules_j, mol_j))
                            continue;

                        auto *molecule_j = cell_j->getMolecule(mol_j);

                        if (molecule_i == molecule_j)
                            continue;

                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_j->getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteraction<
                                        MMChargeTag,
                                        MMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief calculates forces between smoothing-zone molecules and all others
     *
     * @param simulationBox simulation box containing molecules
     * @param physicalData physical data to store energy results
     * @param cellList cell list containing smoothing-zone molecules
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void PotentialCellList::calculateHotspotSmoothingMMForces(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const molsys::CellList     &cellList,
        const WaterModelSettings & /*waterModelSettings*/,
        const PotentialSettings &potentialSettings
    )
    {
        auto _ = scopedTimer(TimerId::Potential, "InterNonBondedSmoothingMM");

        const auto &box = simulationBox.get_box();
        const auto  isWaterMolecule =
            [](const std::vector<size_t> &waterMolecules,
               size_t                     molIndex) -> bool
        {
            return std::ranges::find(waterMolecules, molIndex) !=
                   waterMolecules.end();
        };

        auto totalCoulombEnergy    = EnergyPerMol::zero();
        auto totalNonCoulombEnergy = EnergyPerMol::zero();

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules = cell_i.getWaterMoleculeIndices();

            for (const auto mol_i : cell_i.getSmoothingMoleculeIndices())
            {
                MSTD_HOT_PATH;

                auto *molecule_i = cell_i.getMolecule(mol_i);

                for (const auto mol_j : cell_i.getNonSmoothingMoleculeIndices())
                {
                    if (isWaterMolecule(waterMolecules, mol_i) &&
                        isWaterMolecule(waterMolecules, mol_j))
                        continue;

                    auto *molecule_j = cell_i.getMolecule(mol_j);

                    const auto isMolJCore = molecule_j->get_hybridZone() ==
                                            molsys::HybridZone::CORE;

                    if (isMolJCore)
                    {
                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_i.getAtoms(mol_j))
                            {
                                totalCoulombEnergy +=
                                    calculateSingleCoulombInteractionOneWay<
                                        MMChargeTag,
                                        QMChargeTag>(
                                        *box,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );
                            }
                        }
                    }
                    else
                    {
                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_i.getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteractionOneWay<
                                        MMChargeTag,
                                        QMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_i.getSmoothingMoleculeIndices())
                {
                    auto *molecule_i = cell_i.getMolecule(mol_i);

                    for (const auto mol_j :
                         cell_j->getNonSmoothingMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_i, mol_i) &&
                            isWaterMolecule(waterMolecules_j, mol_j))
                            continue;

                        auto *molecule_j = cell_j->getMolecule(mol_j);

                        const auto isMolJCore = molecule_j->get_hybridZone() ==
                                                molsys::HybridZone::CORE;

                        if (isMolJCore)
                        {
                            for (auto *atom_i : cell_i.getAtoms(mol_i))
                            {
                                for (auto *atom_j : cell_j->getAtoms(mol_j))
                                {
                                    totalCoulombEnergy +=
                                        calculateSingleCoulombInteractionOneWay<
                                            MMChargeTag,
                                            QMChargeTag>(
                                            *box,
                                            *atom_i,
                                            *atom_j,
                                            potentialSettings.get_coulombConfig(
                                            )
                                        );
                                }
                            }
                        }
                        else
                        {
                            for (auto *atom_i : cell_i.getAtoms(mol_i))
                            {
                                for (auto *atom_j : cell_j->getAtoms(mol_j))
                                {
                                    const auto
                                        [coulombEnergy, nonCoulombEnergy] =
                                            calculateSingleInteractionOneWay<
                                                MMChargeTag,
                                                QMChargeTag>(
                                                *box,
                                                *molecule_i,
                                                *molecule_j,
                                                *atom_i,
                                                *atom_j,
                                                potentialSettings
                                                    .get_coulombConfig()
                                            );

                                    totalCoulombEnergy    += coulombEnergy;
                                    totalNonCoulombEnergy += nonCoulombEnergy;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_j->getSmoothingMoleculeIndices())
                {
                    auto *molecule_i = cell_j->getMolecule(mol_i);

                    for (const auto mol_j :
                         cell_i.getNonSmoothingMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_j, mol_i) &&
                            isWaterMolecule(waterMolecules_i, mol_j))
                            continue;

                        auto *molecule_j = cell_i.getMolecule(mol_j);

                        const auto isMolJCore = molecule_j->get_hybridZone() ==
                                                molsys::HybridZone::CORE;

                        if (isMolJCore)
                        {
                            for (auto *atom_i : cell_j->getAtoms(mol_i))
                            {
                                for (auto *atom_j : cell_i.getAtoms(mol_j))
                                {
                                    totalCoulombEnergy +=
                                        calculateSingleCoulombInteractionOneWay<
                                            MMChargeTag,
                                            QMChargeTag>(
                                            *box,
                                            *atom_i,
                                            *atom_j,
                                            potentialSettings.get_coulombConfig(
                                            )
                                        );
                                }
                            }
                        }
                        else
                        {
                            for (auto *atom_i : cell_j->getAtoms(mol_i))
                            {
                                for (auto *atom_j : cell_i.getAtoms(mol_j))
                                {
                                    const auto
                                        [coulombEnergy, nonCoulombEnergy] =
                                            calculateSingleInteractionOneWay<
                                                MMChargeTag,
                                                QMChargeTag>(
                                                *box,
                                                *molecule_i,
                                                *molecule_j,
                                                *atom_i,
                                                *atom_j,
                                                potentialSettings
                                                    .get_coulombConfig()
                                            );

                                    totalCoulombEnergy    += coulombEnergy;
                                    totalNonCoulombEnergy += nonCoulombEnergy;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules = cell_i.getWaterMoleculeIndices();

            for (const auto mol_i : cell_i.getSmoothingMoleculeIndices())
            {
                MSTD_HOT_PATH;

                auto *molecule_i = cell_i.getMolecule(mol_i);

                for (const auto mol_j : cell_i.getSmoothingMoleculeIndices())
                {
                    if (mol_i == mol_j)
                        continue;

                    if (isWaterMolecule(waterMolecules, mol_i) &&
                        isWaterMolecule(waterMolecules, mol_j))
                        continue;

                    auto *molecule_j = cell_i.getMolecule(mol_j);

                    for (auto *atom_i : cell_i.getAtoms(mol_i))
                    {
                        for (auto *atom_j : cell_i.getAtoms(mol_j))
                        {
                            const auto [coulombEnergy, nonCoulombEnergy] =
                                calculateSingleInteractionOneWay<
                                    MMChargeTag,
                                    QMChargeTag>(
                                    *box,
                                    *molecule_i,
                                    *molecule_j,
                                    *atom_i,
                                    *atom_j,
                                    potentialSettings.get_coulombConfig()
                                );

                            totalCoulombEnergy    += coulombEnergy;
                            totalNonCoulombEnergy += nonCoulombEnergy;
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_i.getSmoothingMoleculeIndices())
                {
                    auto *molecule_i = cell_i.getMolecule(mol_i);

                    for (const auto mol_j :
                         cell_j->getSmoothingMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_i, mol_i) &&
                            isWaterMolecule(waterMolecules_j, mol_j))
                            continue;

                        auto *molecule_j = cell_j->getMolecule(mol_j);

                        if (molecule_i == molecule_j)
                            continue;

                        for (auto *atom_i : cell_i.getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_j->getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteractionOneWay<
                                        MMChargeTag,
                                        QMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }

        for (const auto &cell_i : cellList.getCells())
        {
            const auto &waterMolecules_i = cell_i.getWaterMoleculeIndices();

            for (const auto *cell_j : cell_i.getNeighbourCells())
            {
                MSTD_HOT_PATH;

                const auto &waterMolecules_j =
                    cell_j->getWaterMoleculeIndices();

                for (const auto mol_i : cell_j->getSmoothingMoleculeIndices())
                {
                    auto *molecule_i = cell_j->getMolecule(mol_i);

                    for (const auto mol_j :
                         cell_i.getSmoothingMoleculeIndices())
                    {
                        if (isWaterMolecule(waterMolecules_j, mol_i) &&
                            isWaterMolecule(waterMolecules_i, mol_j))
                            continue;

                        auto *molecule_j = cell_i.getMolecule(mol_j);

                        if (molecule_i == molecule_j)
                            continue;

                        for (auto *atom_i : cell_j->getAtoms(mol_i))
                        {
                            for (auto *atom_j : cell_i.getAtoms(mol_j))
                            {
                                const auto [coulombEnergy, nonCoulombEnergy] =
                                    calculateSingleInteractionOneWay<
                                        MMChargeTag,
                                        QMChargeTag>(
                                        *box,
                                        *molecule_i,
                                        *molecule_j,
                                        *atom_i,
                                        *atom_j,
                                        potentialSettings.get_coulombConfig()
                                    );

                                totalCoulombEnergy    += coulombEnergy;
                                totalNonCoulombEnergy += nonCoulombEnergy;
                            }
                        }
                    }
                }
            }
        }

        physicalData.addCoulombEnergy(totalCoulombEnergy);
        physicalData.addNonCoulombEnergy(totalNonCoulombEnergy);
    }

    /**
     * @brief clone the potential
     *
     * @return std::shared_ptr<PotentialCellList>
     */
    std::shared_ptr<Potential> PotentialCellList::clone() const
    {
        return std::make_shared<PotentialCellList>(*this);
    }

}   // namespace pot
