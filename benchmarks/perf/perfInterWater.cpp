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

// Fixed-work micro-benchmark of the intermolecular water kernel (cell list).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <memory>

#include "orthorhombicBox.hpp"
#include "settings.hpp"
#include "strongTypes.hpp"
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
#include "perfAlloc.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "vector3d.hpp"
#include "waterModelSettings.hpp"

static constexpr std::uint64_t ITERATIONS = 50;
static constexpr MolType       WATER_TYPE{1};
static constexpr Distance      CUTOFF                 = 9.0 * angstrom;
static constexpr auto          HYDROGEN_ATOMIC_NUMBER = AtomNumber{1};
static constexpr auto          OXYGEN_ATOMIC_NUMBER   = AtomNumber{8};

int main()
{
    Settings settings;
    settings.potentialSettings.setCoulombRadiusCutoffByUser(CUTOFF);
    settings.potentialSettings.setCoulombRadiusCutoffByUser(CUTOFF);
    settings.waterModelSettings.set_waterInterModelByUser(
        WaterInterModel::SPC_E
    );

    // ~6x6x6 = 216 water molecules (648 atoms) on a 3 Å grid in a 30 Å box.
    constexpr size_t perSide = 6;
    constexpr double spacing = 4.5;

    molsys::SimulationBox simBox;

    molsys::OrthorhombicBox orthoBox{
        {30.0 * angstrom, 30.0 * angstrom, 30.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);
    simBox.setWaterType(WATER_TYPE);

    molsys::MoleculeType waterType;
    waterType.setMoltype(WATER_TYPE);
    waterType.setNumberOfAtoms(3);
    simBox.addMoleculeType(waterType);

    const auto makeAtom = [](std::string_view name,
                             const Pos3D&     pos,
                             const Charge&    charge,
                             AtomNumber       atomicNumber)
    {
        auto atom = std::make_shared<molsys::Atom>();
        atom->setName(name);
        atom->setAtomicNumber(atomicNumber);
        atom->setPosition(pos);
        atom->setAtomType(AtomType{0});
        atom->setInternalGlobalVDWType(VdwType{0});
        atom->setPartialCharge(charge);
        atom->setForceToZero();
        return atom;
    };

    for (size_t ix = 0; ix < perSide; ++ix)
    {
        for (size_t iy = 0; iy < perSide; ++iy)
        {
            for (size_t iz = 0; iz < perSide; ++iz)
            {
                const linalg::Vec3D oxygen{
                    1.0 + (spacing * static_cast<double>(ix)),
                    1.0 + (spacing * static_cast<double>(iy)),
                    1.0 + (spacing * static_cast<double>(iz))
                };

                molsys::Molecule molecule;
                molecule.setMoltype(WATER_TYPE);
                molecule.addAtom(makeAtom(
                    "O",
                    oxygen * angstrom,
                    -0.82 * elementary_charge,
                    OXYGEN_ATOMIC_NUMBER
                ));
                molecule.addAtom(makeAtom(
                    "H",
                    (oxygen + linalg::Vec3D(0.9572, 0.0, 0.0)) * angstrom,
                    0.41 * elementary_charge,
                    HYDROGEN_ATOMIC_NUMBER
                ));
                molecule.addAtom(makeAtom(
                    "H",
                    (oxygen + linalg::Vec3D(-0.24, 0.927, 0.0)) * angstrom,
                    0.41 * elementary_charge,
                    HYDROGEN_ATOMIC_NUMBER
                ));
                simBox.addMolecule(molecule);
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
    cellList.setNumberOfCells(3);
    cellList.resizeCells();
    const auto& coulombCutoff =
        settings.potentialSettings.get_coulombRadiusCutoff();
    cellList.setup(simBox, coulombCutoff);
    cellList.updateCellList(simBox, coulombCutoff, settings.generalSettings);

    auto physicalData = physicalData::PhysicalData();

    perfAllocBegin();

    CALLGRIND_ZERO_STATS;

    for (std::uint64_t i = 0; i < ITERATIONS; ++i)
    {
        interWater.calculate(
            simBox,
            physicalData,
            coulombPot,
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
