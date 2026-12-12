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

// Shared construction helpers for the performance benchmarks, so each
// benchmark does not re-implement the molecule/box/potential setup. This code
// runs before CALLGRIND_ZERO_STATS in every benchmark, so it is excluded from
// the measured instruction count.

#ifndef BENCHMARKS__PERF__PERF_BENCH_SETUP_HPP
#define BENCHMARKS__PERF__PERF_BENCH_SETUP_HPP

#include <cmath>
#include <cstddef>
#include <memory>

#include "atom.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "forceFieldNonCoulombImpl.hpp"
#include "lennardJonesPair.hpp"
#include "matrix.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace pot
{
    class NonCoulombPair;   // forward declaration
}   // namespace pot

namespace benchSetup
{
    struct BenchNonCoulombFFPot
    {
        pot::ForceFieldNonCoulomb nonCoulomb;

        void setNonCoulombPairsMatrix(
            std::size_t                  index1,
            std::size_t                  index2,
            const pot::LennardJonesPair& pair
        );

        void setNonCoulombPairsMatrix(
            const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>& matrix
        );
    };

    inline void BenchNonCoulombFFPot::setNonCoulombPairsMatrix(
        std::size_t                  index1,
        std::size_t                  index2,
        const pot::LennardJonesPair& pair
    )
    {
        nonCoulomb._nonCoulPairsMatPtr->matrix(index1, index2) =
            std::make_shared<pot::LennardJonesPair>(pair);
    }

    inline void BenchNonCoulombFFPot::setNonCoulombPairsMatrix(
        const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>& matrix
    )
    {
        nonCoulomb._nonCoulPairsMatPtr->matrix = matrix;
    }

    /**
     * @brief Parameters for a molecule to be constructed by makeMolecule().
     */
    struct MoleculeParams
    {
        std::size_t nAtoms = 0;
        double      origin = 0.0;
    };

    // A molecule of nAtoms on a compact lattice with mass / velocity / force /
    // shift-force / charge / atom-type / vdW-type set. Atom types alternate
    // 0/1 and charges +/-0.4.
    inline molsys::Molecule makeMolecule(const MoleculeParams& params)
    {
        auto molecule = molsys::Molecule();
        molecule.setMoltype(MolType{1});

        for (std::size_t i = 0; i < params.nAtoms; ++i)
        {
            auto atom = std::make_shared<molsys::Atom>();

            const auto deviation = static_cast<double>(i);
            // Quadratic y-term keeps atoms non-collinear so the bend-force
            // and dihedral kernels exercise their hot path (sin(alpha) != 0).
            const linalg::Vec3D pos{
                params.origin + 1.0 + (0.7 * deviation),
                (0.4 * deviation) + (0.1 * deviation * deviation),
                0.25 * deviation
            };
            atom->setPosition(pos * angstrom);
            // at-rest start (stable for constraints)
            atom->setPositionOld(pos * angstrom);
            atom->setVelocity(
                linalg::Vec3D{0.01 * (deviation + 1.0), -0.015, 0.02} *
                angstrom / s
            );
            atom->setForce(
                linalg::Vec3D{0.1, -0.2, 0.05} * kcal_per_mol / angstrom
            );
            atom->setShiftForce(ShiftForce3D::zero());
            atom->setMass(12.0 * g_per_mol);
            atom->setAtomType(AtomType{i % 2});
            atom->setInternalGlobalVDWType(VdwType{i % 2});
            atom->setPartialCharge(
                (i % 2 == 0) ? 0.4 * elementary_charge
                             : -0.4 * elementary_charge
            );

            molecule.addAtom(atom);
        }

        return molecule;
    }

    // A ForceFieldNonCoulomb with a Lennard-Jones pair for the 0/1 vdW types.
    inline pot::ForceFieldNonCoulomb makeNonCoulomb()
    {
        benchSetup::BenchNonCoulombFFPot potential;
        potential.setNonCoulombPairsMatrix(
            linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>>(2, 2)
        );

        auto pair = pot::LennardJonesPair(
            ExtVdwType(0),
            ExtVdwType(1),
            12.0 * angstrom,
            LJParams{
                .c6  = 2.0 * kcal_per_mol * angstrom6,
                .c12 = 3.0 * kcal_per_mol * angstrom12
            }
        );
        potential.setNonCoulombPairsMatrix(0, 1, pair);
        potential.setNonCoulombPairsMatrix(1, 0, pair);

        return potential.nonCoulomb;
    }

    /**
     * @brief Parameters for a populated SimulationBox to be constructed by
     * makePopulatedBox().
     */
    struct BoxParams
    {
        std::size_t nMolecules;
        std::size_t nAtomsPerMol;
    };

    // A SimulationBox populated with nMolecules of nAtomsPerMol. Both the flat
    // atom list (used by integrator/kinetics) and the molecule list (used by
    // center-of-mass/virial) are filled, and the box totals are computed.
    inline molsys::SimulationBox makePopulatedBox(const BoxParams& params)
    {
        auto box = molsys::SimulationBox();

        molsys::OrthorhombicBox orthoBox{
            {30.0 * angstrom, 30.0 * angstrom, 30.0 * angstrom}
        };
        box.setBox(orthoBox, false);

        for (std::size_t mol = 0; mol < params.nMolecules; ++mol)
        {
            auto molecule = makeMolecule(
                {.nAtoms = params.nAtomsPerMol,
                 .origin = 3.0 * static_cast<double>(mol)}
            );

            for (std::size_t i = 0; i < params.nAtomsPerMol; ++i)
                box.addAtom(molecule.getAtoms()[i]
                );   // share the atom pointers

            box.addMolecule(molecule);
        }

        box.calculateTotalMass();
        box.calculateDegreesOfFreedom();
        box.calculateCenterOfMass();

        return box;
    }

    // Scale all velocities so the box has the given temperature. The velocities
    // of makeMolecule() are tiny (about 1e-6 K); a thermostat with a realistic
    // target would heat such a system explosively instead of doing a steady
    // amount of work.
    inline void scaleVelocitiesToTemperature(
        molsys::SimulationBox& simulationBox,
        const Temperature&     temperature
    )
    {
        const auto factor = mstd::sqrt(
            tempRatio(temperature, simulationBox.calculateTemperature())
        );
        for (auto& atom : simulationBox.get_atoms())
            atom->setVelocity(atom->getVelocity() * factor);
    }
}   // namespace benchSetup

#endif   // BENCHMARKS__PERF__PERF_BENCH_SETUP_HPP
