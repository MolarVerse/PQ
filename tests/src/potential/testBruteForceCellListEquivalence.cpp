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

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "atom.hpp"
#include "celllist.hpp"
#include "coulombPotential.hpp"
#include "coulombShiftedPotential.hpp"
#include "generalSettings.hpp"
#include "guffNonCoulomb.hpp"
#include "hybridSettings.hpp"
#include "lennardJonesPair.hpp"
#include "matrixNear.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potentialBruteForce.hpp"
#include "potentialCellList.hpp"
#include "potentialSettings.hpp"
#include "privateHelper/potentialSettingsUtils.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "virial.hpp"

namespace
{

    // Box / cell layout is chosen so that the periodic neighbour offsets do not
    // alias the same physical cell: with nNeighbour = ceil(cutoff / cellSize)
    // we must have cellsPerSide >= 2 * nNeighbour + 1. Here cellSize = 5 and
    // cutoff = 4 yield nNeighbour = 1, so 3 cells per side are sufficient and
    // the half-neighbour list in molsys::CellList visits each cell pair exactly
    // once.
    constexpr Distance kBoxEdge        = 15.0 * angstrom;
    constexpr Distance kCoulombCutoff  = 4.0 * angstrom;
    constexpr double   kForceTolerance = 1.0e-10;

    struct Placement
    {
        MolType molType;
        Pos3D   position;
    };

    /*
     * Build a molsys::SimulationBox with two single-atom molecule types and a
     * handful of molecules placed so the workload exercises both code paths in
     * PotentialCellList: pairs inside the same cell and pairs across
     * neighbouring cells, with some pairs above and below the cutoff.
     *
     * Each call constructs independent Atom shared_ptrs, so two boxes built
     * from the same placements are completely decoupled and can be
     * force-evaluated with the two potentials in parallel.
     */
    molsys::SimulationBox buildSimulationBox(
        const std::vector<Placement> &placements
    )
    {
        molsys::SimulationBox simBox;

        molsys::OrthorhombicBox orthoBox{{kBoxEdge, kBoxEdge, kBoxEdge}};
        simBox.setBox(orthoBox, false);

        auto buildMoleculeType = [](MolType molType, const Charge &charge)
        {
            molsys::MoleculeType molType_;
            molType_.set_moltype(molType);
            molType_.setNumberOfAtoms(1);
            molType_.add_externalAtomTypes(ExtAtomType{molType.get()});
            molType_.addExternalToInternalAtomTypeElement(
                ExtAtomType{molType.get()},
                AtomType{0}
            );
            molType_.add_partialCharges(charge);
            molType_.add_atomTypes(AtomType{0});
            return molType_;
        };

        simBox.add_moleculeTypes(
            buildMoleculeType(MolType{1}, 0.5 * elementary_charge)
        );
        simBox.add_moleculeTypes(
            buildMoleculeType(MolType{2}, -0.3 * elementary_charge)
        );

        for (const auto &placement : placements)
        {
            molsys::Atom atom;
            atom.set_position(placement.position);
            atom.set_atomType(AtomType{0});
            atom.set_externalAtomType(ExtAtomType{placement.molType.get()});
            atom.set_partialCharge(
                placement.molType == MolType{1} ? 0.5 * elementary_charge
                                                : -0.3 * elementary_charge
            );
            atom.set_internalGlobalVDWType(VdwType{0});
            atom.set_force(Force3D::zero());

            molsys::Molecule molecule{MolType{0}};
            molecule.set_moltype(placement.molType);

            simBox.addMolecule({.molecule = molecule, .atoms = {atom}});
        }

        return simBox;
    }

    std::shared_ptr<pot::GuffNonCoulomb> buildGuffNonCoulomb()
    {
        auto guff = std::make_shared<pot::GuffNonCoulomb>();
        guff->resizeGuff(2);
        for (size_t m1 = 0; m1 < 2; ++m1)
        {
            guff->resizeGuff(m1, 2);
            for (size_t m2 = 0; m2 < 2; ++m2)
            {
                guff->resizeGuff(m1, m2, 1);
                guff->resizeGuff(m1, m2, 0, 1);
            }
        }

        const auto pair = std::make_shared<pot::LennardJonesPair>(
            kCoulombCutoff,
            LJParams{
                .c6  = -1.0 * kcal_per_mol * angstrom6,
                .c12 = 1.0 * kcal_per_mol * angstrom12
            }
        );

        for (size_t m1 = 1; m1 <= 2; ++m1)
        {
            for (size_t m2 = 1; m2 <= 2; ++m2)
            {
                guff->setGuffNonCoulPair(
                    {MolType{m1}, MolType{m2}, AtomType{0}, AtomType{0}},
                    pair
                );
            }
        }

        return guff;
    }

    VirialPerMol bruteForceVirial(
        const std::vector<Placement> &placements,
        const Settings               &settings
    )
    {
        auto simBox = buildSimulationBox(placements);

        physicalData::PhysicalData physicalData;

        const HybridSettings     hybridSettings;
        pot::PotentialBruteForce bruteForce(hybridSettings);
        bruteForce.makeCoulombPotential(
            pot::CoulombShiftedPotential(settings.potentialSettings)
        );
        bruteForce.setNonCoulombPotential(buildGuffNonCoulomb());

        molsys::CellList dummyCellList;
        bruteForce.calculateForces(
            simBox,
            physicalData,
            dummyCellList,
            settings.waterModelSettings,
            settings.potentialSettings
        );

        return virial::calculateVirial(simBox);
    }

}   // namespace

TEST(PotentialEquivalence, BruteForceMatchesCellList)
{
    Settings settings;
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCoulombCutoff);
    PotentialSettingsUtils::setEnergyCutoff(
        settings.potentialSettings,
        0.0 / angstrom
    );
    PotentialSettingsUtils::setForceCutoff(
        settings.potentialSettings,
        0.0 / angstrom2
    );

    // Cell layout: box 15 Å, 3 cells per side, cellSize 5 Å, cutoff 4 Å.
    // Cells per axis: [-7.5,-2.5], [-2.5,+2.5], [+2.5,+7.5]. Placements are
    // spread so both paths see at least one in-cutoff pair inside the same
    // cell, one in-cutoff pair across neighbouring cells (including across a
    // periodic boundary), and an out-of-cutoff pair both paths must skip.
    const std::vector<Placement> placements = {
        {.molType  = MolType{1},
         .position = linalg::Vec3D{-5.0, -5.0, -5.0} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{-3.0, -4.0, -3.5} * angstrom},
        {.molType  = MolType{1},
         .position = linalg::Vec3D{1.0, 1.5, 2.0} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{2.0, 2.5, 3.5} * angstrom},
        {.molType  = MolType{1},
         .position = linalg::Vec3D{-1.0, 3.0, 1.0} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{7.0, -7.0, 6.0} * angstrom},
    };

    auto simBoxBF = buildSimulationBox(placements);
    auto simBoxCL = buildSimulationBox(placements);

    physicalData::PhysicalData physicalDataBF;
    physicalData::PhysicalData physicalDataCL;

    const HybridSettings     hybridSettings;
    pot::PotentialBruteForce bruteForce(hybridSettings);
    bruteForce.makeCoulombPotential(
        pot::CoulombShiftedPotential(settings.potentialSettings)
    );
    bruteForce.setNonCoulombPotential(buildGuffNonCoulomb());

    pot::PotentialCellList cellListPotential(hybridSettings);
    cellListPotential.makeCoulombPotential(
        pot::CoulombShiftedPotential(settings.potentialSettings)
    );
    cellListPotential.setNonCoulombPotential(buildGuffNonCoulomb());

    // Brute force ignores its molsys::CellList argument; pass a
    // default-constructed one purely to satisfy the signature.
    molsys::CellList dummyCellList;
    bruteForce.calculateForces(
        simBoxBF,
        physicalDataBF,
        dummyCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );

    settings.generalSettings.activateCellListByUser();

    molsys::CellList cellList;
    cellList.setNumberOfCells(3);
    cellList.resizeCells();
    cellList.setup(
        simBoxCL,
        settings.potentialSettings.get_coulombRadiusCutoff()
    );
    cellList.updateCellList(
        simBoxCL,
        settings.potentialSettings.get_coulombRadiusCutoff(),
        settings.generalSettings
    );
    cellListPotential.calculateForces(
        simBoxCL,
        physicalDataCL,
        cellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );

    EXPECT_NEAR(
        physicalDataBF.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        physicalDataCL.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        kForceTolerance
    );
    EXPECT_NEAR(
        physicalDataBF.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        physicalDataCL.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        kForceTolerance
    );

    ASSERT_EQ(simBoxBF.getNumberOfMolecules(), simBoxCL.getNumberOfMolecules());
    for (size_t i = 0; i < simBoxBF.getNumberOfMolecules(); ++i)
    {
        const auto molBF = simBoxBF.getMolView(MoleculeIndex{i});
        const auto molCL = simBoxCL.getMolView(MoleculeIndex{i});

        ASSERT_EQ(
            molBF.get_molInfo()->get_numberOfAtoms(),
            molCL.get_molInfo()->get_numberOfAtoms()
        );

        for (MolecularAtomIndex atomIdx{0};
             atomIdx.get() < molBF.get_molInfo()->get_numberOfAtoms();
             ++atomIdx)
        {
            const auto &fBF = molBF.getAtomForce(atomIdx);
            const auto &fCL = molCL.getAtomForce(atomIdx);

            EXPECT_NEAR(
                fBF.numerical_value_in(kcal_per_mol / angstrom)[0],
                fCL.numerical_value_in(kcal_per_mol / angstrom)[0],
                kForceTolerance
            ) << "force x mismatch on molecule "
              << i << " atom " << atomIdx.get();
            EXPECT_NEAR(
                fBF.numerical_value_in(kcal_per_mol / angstrom)[1],
                fCL.numerical_value_in(kcal_per_mol / angstrom)[1],
                kForceTolerance
            ) << "force y mismatch on molecule "
              << i << " atom " << atomIdx.get();
            EXPECT_NEAR(
                fBF.numerical_value_in(kcal_per_mol / angstrom)[2],
                fCL.numerical_value_in(kcal_per_mol / angstrom)[2],
                kForceTolerance
            ) << "force z mismatch on molecule "
              << i << " atom " << atomIdx.get();
        }
    }
}

TEST(PotentialEquivalence, VirialDoesNotDependOnThePeriodicImage)
{
    Settings settings;
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCoulombCutoff);
    PotentialSettingsUtils::setEnergyCutoff(
        settings.potentialSettings,
        0.0 / angstrom
    );
    PotentialSettingsUtils::setForceCutoff(
        settings.potentialSettings,
        0.0 / angstrom2
    );

    // two pairs interact across the box boundary, not along a box axis
    const std::vector<Placement> wrapped = {
        {.molType  = MolType{1},
         .position = linalg::Vec3D{7.0, 1.0, 0.5} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{-7.0, 2.0, -0.5} * angstrom},
        {.molType  = MolType{1},
         .position = linalg::Vec3D{0.5, 7.0, 6.8} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{1.5, -7.2, -6.9} * angstrom},
        {.molType  = MolType{1},
         .position = linalg::Vec3D{-2.0, -1.0, 3.0} * angstrom},
        {.molType  = MolType{2},
         .position = linalg::Vec3D{-3.5, -2.0, 2.0} * angstrom},
    };

    // the same atoms with both pairs stored next to each other: no shift
    auto unwrapped        = wrapped;
    unwrapped[1].position = linalg::Vec3D{8.0, 2.0, -0.5} * angstrom;
    unwrapped[3].position = linalg::Vec3D{1.5, 7.8, 8.1} * angstrom;

    const auto virialWrapped =
        bruteForceVirial(wrapped, settings).numerical_value_in(kcal_per_mol);
    const auto virialUnwrapped =
        bruteForceVirial(unwrapped, settings).numerical_value_in(kcal_per_mol);

    EXPECT_GT(std::abs(virialUnwrapped[0][1]), 1.0);
    EXPECT_GT(std::abs(virialUnwrapped[1][2]), 1.0);
    EXPECT_MATRIX_NEAR(virialWrapped, virialUnwrapped, kForceTolerance);
}
