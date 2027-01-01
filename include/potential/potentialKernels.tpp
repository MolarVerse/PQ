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

#ifndef POTENTIAL__POTENTIAL_KERNELS_TPP
#define POTENTIAL__POTENTIAL_KERNELS_TPP

/**
 * @file potentialKernels.tpp
 *
 * @brief Definitions of the per-pair non-bonded kernels of pot::Potential.
 *
 * @details These kernels run once per atom pair, so the translation units
 * that contain the pair loops (potentialBruteForce.cpp, potentialCellList.cpp)
 * must see the definitions to be able to inline them (there is no LTO in a
 * default build). The definitions need the complete types of molsys::Box,
 * molsys::Molecule, ... which is why they are NOT part of potential.hpp or
 * potential.tpp: including this header from a public header would pull
 * box.hpp into all of its dependents again.
 *
 * Only include this header from .cpp files. The instantiations that are needed
 * elsewhere (e.g. tests) are provided explicitly in potential.cpp.
 */

#include <cmath>
#include <tuple>
#include <utility>

#include "atom.hpp"
#include "box.hpp"
#include "coulombPotential.hpp"
#include "molecule.hpp"
#include "potential.hpp"
#include "potentialSettings.hpp"

namespace pot
{

    /**
     * @brief Calculate non-bonded inter-molecular interactions between two
     * atoms
     *
     * @details This template function computes both Coulombic and non-Coulombic
     * interactions between two atoms from different molecules. The charge types
     * are determined at compile time using template specialization, allowing
     * for efficient QM/MM hybrid calculations. The function applies periodic
     * boundary conditions, calculates distances, and evaluates both
     * electrostatic and van der Waals interactions within their respective
     * cutoff radii.
     *
     * @tparam ChargeTag1 Charge type for atom1 (QMChargeTag or MMChargeTag)
     * @tparam ChargeTag2 Charge type for atom2 (QMChargeTag or MMChargeTag)
     * @param box Simulation box for periodic boundary conditions
     * @param mol1 First molecule containing atom1
     * @param mol2 Second molecule containing atom2
     * @param atom1 First atom in the interaction pair
     * @param atom2 Second atom in the interaction pair
     * @return std::pair<EnergyPerMol, EnergyPerMol> Coulomb energy and
     * non-Coulomb energy
     */
    template <typename ChargeTag1, typename ChargeTag2>
    std::pair<EnergyPerMol, EnergyPerMol> Potential::calculateSingleInteraction(
        const molsys::Box            &box,
        molsys::Molecule             &mol1,
        molsys::Molecule             &mol2,
        molsys::Atom                 &atom1,
        molsys::Atom                 &atom2,
        const CoulombPotentialConfig &config
    ) const
    {
        auto coulombEnergy    = EnergyPerMol::zero();
        auto nonCoulombEnergy = EnergyPerMol::zero();

        const auto xyz_i = atom1.get_position();
        const auto xyz_j = atom2.get_position();

        auto dxyz = (xyz_i - xyz_j);

        const auto txyz = -box.calcShiftVector(dxyz);

        dxyz += txyz;

        const auto distanceSquared = normSquared(dxyz);

        if (distanceSquared < config.cutoffSquared)
        {
            const auto distance   = mstd::sqrt(distanceSquared);
            const auto atomType_i = atom1.get_atomType();
            const auto atomType_j = atom2.get_atomType();

            const auto globalVdwType_i = atom1.get_internalGlobalVDWType();
            const auto globalVdwType_j = atom2.get_internalGlobalVDWType();

            const auto moltype_i = mol1.get_moltype();
            const auto moltype_j = mol2.get_moltype();

            const std::tuple combinedIdx{
                moltype_i,
                moltype_j,
                atomType_i,
                atomType_j
            };

            const auto charge_i = getPartialCharge<ChargeTag1>(atom1);
            const auto charge_j = getPartialCharge<ChargeTag2>(atom2);

            const auto coulombPreFactor = charge_i * charge_j;

            auto [coulE, coulF] =
                _coulombPotential->calculate(distance, coulombPreFactor);
            coulombEnergy = coulE;

            const auto nonCoulPair = _nonCoulombPot->getNonCoulPair(
                combinedIdx,
                {globalVdwType_i, globalVdwType_j}
            );
            const auto rncCutoff = nonCoulPair->get_radialCutoff();

            if (distance < rncCutoff)
            {
                const auto &[nonCoulE, nonCoulF] =
                    nonCoulPair->calculate(distance);
                nonCoulombEnergy = nonCoulE;

                coulF += nonCoulF;
            }

            const auto forcexyz = dxyz * (coulF / distance);

            const auto shiftForcexyz = forcexyz * txyz;

            atom1.add_force(forcexyz);
            atom2.add_force(-forcexyz);

            atom1.add_shiftForce(shiftForcexyz);
        }

        return {coulombEnergy, nonCoulombEnergy};
    }

    /**
     * @brief Calculate single Coulomb interaction between two atoms
     *
     * @details This template function computes only the electrostatic
     * interaction between two atoms, ignoring van der Waals forces. It's
     * optimized for cases where only Coulombic interactions are needed. The
     * function applies periodic boundary conditions and respects the
     * Coulomb cutoff radius.
     *
     * @tparam ChargeTag1 Charge type for atom1 (QMChargeTag or MMChargeTag)
     * @tparam ChargeTag2 Charge type for atom2 (QMChargeTag or MMChargeTag)
     * @param box Simulation box for periodic boundary conditions
     * @param atom1 First atom in the interaction pair
     * @param atom2 Second atom in the interaction pair
     * @return EnergyPerMol Coulomb energy of the interaction
     */
    template <typename ChargeTag1, typename ChargeTag2>
    EnergyPerMol Potential::calculateSingleCoulombInteraction(
        const molsys::Box            &box,
        molsys::Atom                 &atom1,
        molsys::Atom                 &atom2,
        const CoulombPotentialConfig &config
    ) const
    {
        auto coulombEnergy = EnergyPerMol::zero();

        const auto xyz_i = atom1.get_position();
        const auto xyz_j = atom2.get_position();

        auto dxyz = xyz_i - xyz_j;

        const auto txyz = -box.calcShiftVector(dxyz);

        dxyz += txyz;

        const auto distanceSquared = normSquared(dxyz);

        if (distanceSquared < config.cutoffSquared)
        {
            const auto distance = mstd::sqrt(distanceSquared);

            const auto charge_i = getPartialCharge<ChargeTag1>(atom1);
            const auto charge_j = getPartialCharge<ChargeTag2>(atom2);

            const auto coulombPreFactor = charge_i * charge_j;

            auto [coulE, coulF] =
                _coulombPotential->calculate(distance, coulombPreFactor);
            coulombEnergy = coulE;

            const auto forcexyz = dxyz * (coulF / distance);

            const auto shiftForcexyz = forcexyz * txyz;

            atom1.add_force(forcexyz);
            atom2.add_force(-forcexyz);

            atom1.add_shiftForce(shiftForcexyz);
        }

        return coulombEnergy;
    }

    /**
     * @brief Calculate one-way non-bonded interactions between two atoms
     *
     * @details This template function is similar to
     * calculateSingleInteraction but applies forces only to the first atom
     * (atom1). This is useful in specific algorithmic contexts where force
     * symmetry is handled elsewhere or when calculating interactions in a
     * one-directional manner. The function still computes both Coulombic
     * and non-Coulombic interactions but only updates forces and shift
     * forces for atom1.
     *
     * @tparam ChargeTag1 Charge type for atom1 (QMChargeTag or MMChargeTag)
     * @tparam ChargeTag2 Charge type for atom2 (QMChargeTag or MMChargeTag)
     * @param box Simulation box for periodic boundary conditions
     * @param mol1 First molecule containing atom1
     * @param mol2 Second molecule containing atom2
     * @param atom1 First atom in the interaction pair (receives forces)
     * @param atom2 Second atom in the interaction pair (no forces applied)
     * @return std::pair<EnergyPerMol, EnergyPerMol> Coulomb energy and
     * non-Coulomb energy
     */
    template <typename ChargeTag1, typename ChargeTag2>
    std::pair<EnergyPerMol, EnergyPerMol> Potential::
        calculateSingleInteractionOneWay(
            const molsys::Box            &box,
            molsys::Molecule             &mol1,
            molsys::Molecule             &mol2,
            molsys::Atom                 &atom1,
            molsys::Atom                 &atom2,
            const CoulombPotentialConfig &config
        ) const
    {
        auto coulombEnergy    = EnergyPerMol::zero();
        auto nonCoulombEnergy = EnergyPerMol::zero();

        const auto xyz_i = atom1.get_position();
        const auto xyz_j = atom2.get_position();

        auto dxyz = (xyz_i - xyz_j);

        const auto txyz = -box.calcShiftVector(dxyz);

        dxyz += txyz;

        const auto distanceSquared = normSquared(dxyz);

        if (distanceSquared < config.cutoffSquared)
        {
            const auto distance   = mstd::sqrt(distanceSquared);
            const auto atomType_i = atom1.get_atomType();
            const auto atomType_j = atom2.get_atomType();

            const auto globalVdwType_i = atom1.get_internalGlobalVDWType();
            const auto globalVdwType_j = atom2.get_internalGlobalVDWType();

            const auto moltype_i = mol1.get_moltype();
            const auto moltype_j = mol2.get_moltype();

            const std::tuple combinedIdx{
                moltype_i,
                moltype_j,
                atomType_i,
                atomType_j
            };

            const auto charge_i = getPartialCharge<ChargeTag1>(atom1);
            const auto charge_j = getPartialCharge<ChargeTag2>(atom2);

            const auto coulombPreFactor = charge_i * charge_j;

            auto [coulE, coulF] =
                _coulombPotential->calculate(distance, coulombPreFactor);
            coulombEnergy = coulE;

            const auto nonCoulPair = _nonCoulombPot->getNonCoulPair(
                combinedIdx,
                {globalVdwType_i, globalVdwType_j}
            );
            const auto rncCutoff = nonCoulPair->get_radialCutoff();

            if (distance < rncCutoff)
            {
                const auto &[nonCoulE, nonCoulF] =
                    nonCoulPair->calculate(distance);
                nonCoulombEnergy = nonCoulE;

                coulF += nonCoulF;
            }

            const auto forcexyz = dxyz * (coulF / distance);

            const auto shiftForcexyz = forcexyz * txyz;

            atom1.add_force(forcexyz);

            atom1.add_shiftForce(shiftForcexyz);
        }

        return {coulombEnergy, nonCoulombEnergy};
    }

    /**
     * @brief Calculate one-way single Coulomb interaction between two atoms
     *
     * @details This template function computes only the electrostatic
     * interaction between two atoms in one way, ignoring van der Waals forces. It's
     * optimized for cases where only Coulombic interactions are needed. The
     * function applies periodic boundary conditions and respects the
     * Coulomb cutoff radius.
     *
     * @tparam ChargeTag1 Charge type for atom1 (QMChargeTag or MMChargeTag)
     * @tparam ChargeTag2 Charge type for atom2 (QMChargeTag or MMChargeTag)
     * @param box Simulation box for periodic boundary conditions
     * @param atom1 First atom in the interaction pair
     * @param atom2 Second atom in the interaction pair
     * @return EnergyPerMol Coulomb energy of the interaction
     */
    template <typename ChargeTag1, typename ChargeTag2>
    EnergyPerMol Potential::calculateSingleCoulombInteractionOneWay(
        const molsys::Box            &box,
        molsys::Atom                 &atom1,
        molsys::Atom                 &atom2,
        const CoulombPotentialConfig &config
    ) const
    {
        auto coulombEnergy = EnergyPerMol::zero();

        const auto xyz_i = atom1.get_position();
        const auto xyz_j = atom2.get_position();

        auto dxyz = xyz_i - xyz_j;

        const auto txyz = -box.calcShiftVector(dxyz);

        dxyz += txyz;

        const auto distanceSquared = normSquared(dxyz);

        if (distanceSquared < config.cutoffSquared)
        {
            const auto distance = mstd::sqrt(distanceSquared);

            const auto charge_i = getPartialCharge<ChargeTag1>(atom1);
            const auto charge_j = getPartialCharge<ChargeTag2>(atom2);

            const auto coulombPreFactor = charge_i * charge_j;

            auto [coulE, coulF] =
                _coulombPotential->calculate(distance, coulombPreFactor);
            coulombEnergy = coulE;

            const auto forcexyz = dxyz * (coulF / distance);

            const auto shiftForcexyz = forcexyz * txyz;

            atom1.add_force(forcexyz);

            atom1.add_shiftForce(shiftForcexyz);
        }

        return coulombEnergy;
    }

}   // namespace pot

#endif   // POTENTIAL__POTENTIAL_KERNELS_TPP
