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

#include "virial.hpp"

#include "globalTimer.hpp"
#include "manostatSettings.hpp"
#include "simulationBox.hpp"
#include "timerId.hpp"
#include "units/unit_types.hpp"

namespace virial
{

    /**
     * @brief Calculate virial tensor and reset shift forces to zero in
     * simulation box
     *
     * @param simulationBox simulation box containing all atoms
     * @return VirialPerMol calculated virial tensor
     *
     * @details This is an overloaded version of calculateVirial that computes
     * the virial tensor for all atoms in the simulation box and returns it
     * directly without storing it in the member variable or modifying the
     * PhysicalData object. It includes contributions from both atomic forces
     * and shift forces (from periodic boundary conditions). After calculation,
     * shift forces are reset to zero. This version is useful when you need the
     * virial value without side effects on the object state.
     */
    VirialPerMol calculateVirial(molsys::SimulationBox &simulationBox)
    {
        auto _ = scopedTimer(TimerId::VirialCalc, "calculateVirial");

        VirialPerMol virial = VirialPerMol::zero();

        for (auto &atom : simulationBox.getAtomsNew())
        {
            const auto forcexyz      = atom.get_force();
            const auto shiftForcexyz = atom.get_shiftForce();
            const auto xyz           = atom.get_position();

            const auto tensor = tensorProduct(xyz, forcexyz);

            virial += tensor + diagonalMatrix(shiftForcexyz);

            atom.set_shiftForce(ShiftForce::zero());
        }

        return virial;
    }

    /**
     * @brief Calculate virial contribution from QM atoms only without side
     * effects
     *
     * @details calculates the virial tensor for QM atoms using the tensor
     * product of atomic positions and forces. This is used in hybrid QM/MM
     * simulations to compute the QM contribution to the total virial tensor.
     *
     * @warning This function assumes the center of the QM region is at the
     * origin of the box. As a result the shift forces from periodic images are
     * taken to be zero and are not considered.
     *
     * @param simulationBox simulation box containing QM atoms
     * @return VirialPerMol virial tensor from QM atoms
     */
    VirialPerMol calculateQMVirial(const molsys::SimulationBox &simulationBox)
    {
        auto _ = scopedTimer(TimerId::VirialCalc, "calculateQMVirial");

        VirialPerMol virial = VirialPerMol::zero();

        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            const auto forcexyz = atom.get_force();
            const auto xyz      = atom.get_position();

            virial += tensorProduct(xyz, forcexyz);
        }

        return virial;
    }

    /**
     * @brief Calculate intramolecular virial correction tensor without side
     * effects
     *
     * @details Computes the intramolecular virial correction from current
     * atomic forces and positions relative to each molecule's center of mass.
     * This function only returns the correction tensor and does not modify
     * member state or PhysicalData.
     *
     * @param simulationBox simulation box containing molecules
     * @param manostatSettings The settings object containing information about
     * the virial calculation type and other relevant parameters.
     *
     * @return linalg::tensor3D Intramolecular virial correction tensor
     */
    VirialPerMol intraMolecularVirialCorrection(
        const molsys::SimulationBox &simulationBox,
        const ManostatSettings      &manostatSettings
    )
    {
        auto _ =
            scopedTimer(TimerId::VirialCalc, "intraMolecularVirialCorrection");

        VirialPerMol virial = VirialPerMol::zero();

        if (manostatSettings.get_virial() == VirialType::ATOMIC)
            return virial;

        for (const auto &molecule : simulationBox.getMolViews())
        {
            const auto &centerOfMass =
                molecule.get_molInfo()->get_centerOfMass();

            for (const auto &atom : molecule.get_atoms())
            {
                const auto forcexyz = atom->get_force();
                const auto xyz      = atom->get_position();

                auto dxyz = xyz - centerOfMass;

                simulationBox.applyPBC(dxyz);

                virial -= tensorProduct(dxyz, forcexyz);
            }
        }

        return virial;
    }

}   // namespace virial
