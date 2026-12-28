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

#ifndef BENCHMARKS__PERF__PERF_WATER_SCALING_HPP
#define BENCHMARKS__PERF__PERF_WATER_SCALING_HPP

// Shared body of the cell list / inter-water scaling benchmarks: a cubic grid
// of perSide^3 water molecules (4.5 A spacing, so the density is the same for
// every size), the number of cells grows with the box (cell edge >= cutoff).
// Each iteration updates the cell list and computes the inter-water forces, so
// the cost per iteration should grow linearly with the number of molecules.

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <utility>

#include "settings.hpp"
#include "units/units.hpp"

#ifdef PQ_WITH_CALLGRIND
#include <valgrind/callgrind.h>
#else
#define CALLGRIND_ZERO_STATS
#endif

#include "atom.hpp"
#include "celllist.hpp"
#include "coulombShiftedPotential.hpp"
#include "generalSettings.hpp"
#include "interWater.hpp"
#include "lennardJonesPair.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "orthorhombicBox.hpp"
#include "perfAlloc.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "vector3d.hpp"
#include "waterModelSettings.hpp"

namespace benchWaterScaling
{
    inline constexpr MolType  WATER_TYPE{1};
    inline constexpr Distance CUTOFF                 = 9.0 * angstrom;
    inline constexpr double   SPACING                = 4.5;
    inline constexpr auto     HYDROGEN_ATOMIC_NUMBER = AtomNumber{1};
    inline constexpr auto     OXYGEN_ATOMIC_NUMBER   = AtomNumber{8};

    inline int run(
        std::size_t   perSide,
        std::uint64_t iterations,
        Settings      settings
    )
    {
        settings.potentialSettings.setCoulombRadiusCutoffByUser(CUTOFF);
        settings.potentialSettings.finalize(JobType::MM_MD);
        settings.waterModelSettings.set_waterInterModelByUser(
            WaterInterModel::SPC_E
        );

        const double boxLength = (SPACING * static_cast<double>(perSide)) + 3.0;
        const auto   numberOfCells = static_cast<size_t>(
            boxLength / CUTOFF.numerical_value_in(angstrom)
        );

        molsys::SimulationBox   simBox;
        molsys::OrthorhombicBox orthoBox{
            {boxLength * angstrom, boxLength * angstrom, boxLength * angstrom}
        };
        simBox.setBox(orthoBox, false);
        simBox.set_waterType(WATER_TYPE);

        molsys::MoleculeType waterType;
        waterType.set_moltype(WATER_TYPE);
        waterType.setNumberOfAtoms(3);
        simBox.add_moleculeTypes(waterType);

        const auto makeAtom = [](const std::string& name,
                                 const Pos3D&       pos,
                                 double             charge,
                                 AtomNumber         atomicNumber)
        {
            molsys::Atom atom;
            atom.set_name(name);
            atom.set_atomicNumber(atomicNumber);
            atom.set_position(pos);
            atom.set_atomType(AtomType{0});
            atom.set_internalGlobalVDWType(VdwType{0});
            atom.set_partialCharge(charge * elementary_charge);
            atom.set_force(Force3D::zero());
            return atom;
        };

        for (size_t ix = 0; ix < perSide; ++ix)
        {
            for (size_t iy = 0; iy < perSide; ++iy)
            {
                for (size_t iz = 0; iz < perSide; ++iz)
                {
                    const linalg::Vec3D oxygen{
                        1.0 + (SPACING * static_cast<double>(ix)),
                        1.0 + (SPACING * static_cast<double>(iy)),
                        1.0 + (SPACING * static_cast<double>(iz))
                    };

                    molsys::Molecule molecule{WATER_TYPE};
                    auto             oxygenAtom = makeAtom(
                        "O",
                        oxygen * angstrom,
                        -0.82,
                        OXYGEN_ATOMIC_NUMBER
                    );
                    auto hydrogenAtom1 = makeAtom(
                        "H",
                        (oxygen + linalg::Vec3D(0.9572, 0.0, 0.0)) * angstrom,
                        0.41,
                        HYDROGEN_ATOMIC_NUMBER
                    );
                    auto hydrogenAtom2 = makeAtom(
                        "H",
                        (oxygen + linalg::Vec3D(-0.24, 0.927, 0.0)) * angstrom,
                        0.41,
                        HYDROGEN_ATOMIC_NUMBER
                    );
                    simBox.addMolecule(
                        {.molecule = molecule,
                         .atoms    = {oxygenAtom, hydrogenAtom1, hydrogenAtom2}}
                    );
                }
            }
        }

        waterModel::InterWaterState state;
        state.oxygenCharge     = -0.82 * elementary_charge;
        state.hydrogenCharge   = 0.41 * elementary_charge;
        state.nonCoulombPairOO = std::make_unique<pot::LennardJonesPair>(
            CUTOFF,
            LJParams{
                .c6  = 2.0 * kcal_per_mol * angstrom6,
                .c12 = 4.0 * kcal_per_mol * angstrom12
            }
        );
        state.nonCoulombPairOH = std::make_unique<pot::LennardJonesPair>(
            CUTOFF,
            LJParams{
                .c6  = 0.5 * kcal_per_mol * angstrom6,
                .c12 = 1.5 * kcal_per_mol * angstrom12
            }
        );
        state.nonCoulombPairHH = std::make_unique<pot::LennardJonesPair>(
            CUTOFF,
            LJParams{
                .c6  = 0.2 * kcal_per_mol * angstrom6,
                .c12 = 0.8 * kcal_per_mol * angstrom12
            }
        );

        waterModel::InterWater interWater(
            std::move(state),
            std::make_unique<waterModel::InterWaterStrategyCellList>(
                settings.hybridSettings
            ),
            settings.potentialSettings
        );
        auto coulombPot = std::make_shared<pot::CoulombShiftedPotential>(
            settings.potentialSettings
        );

        settings.generalSettings.activateCellListByUser();
        molsys::CellList cellList;
        cellList.setNumberOfCells(numberOfCells);
        cellList.resizeCells();
        cellList.setup(
            simBox,
            settings.potentialSettings.get_coulombRadiusCutoff()
        );

        auto physicalData = physicalData::PhysicalData();

        perfAllocBegin();

        CALLGRIND_ZERO_STATS;

        for (std::uint64_t i = 0; i < iterations; ++i)
        {
            cellList.updateCellList(
                simBox,
                settings.potentialSettings.get_coulombRadiusCutoff(),
                settings.generalSettings
            );
            interWater.calculate(
                simBox,
                physicalData,
                *coulombPot,
                cellList,
                settings.potentialSettings
            );
        }

        // read state so the loop cannot be optimized away
        std::cout << std::fixed << std::setprecision(6)
                  << physicalData.get_coulombEnergy() << " "
                  << physicalData.get_nonCoulombEnergy() << "\n";
        return 0;
    }
}   // namespace benchWaterScaling

#endif   // BENCHMARKS__PERF__PERF_WATER_SCALING_HPP
