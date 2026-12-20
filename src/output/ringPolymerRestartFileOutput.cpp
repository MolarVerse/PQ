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

#include "ringPolymerRestartFileOutput.hpp"

#include <format>
#include <ostream>
#include <sstream>
#include <vector>

#include "molecule.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace out
{
    /**
     * @brief Write the restart file for all beads
     *
     * @param beads
     */
    void RingPolymerRestartFileOutput::write(
        const std::vector<molsys::SimulationBox> &beads
    )
    {
        std::ostringstream buffer;

        const auto nBeads = beads.size();

        for (size_t i = 0; i < nBeads; ++i)
        {
            for (const auto &molecule : beads[i].getMolViews())
            {
                const size_t nAtoms =
                    molecule.get_molInfo()->getNumberOfAtoms();
                for (MolecularAtomIndex j{0}; j.get() < nAtoms; ++j)
                {
                    const auto atomName =
                        molecule.get_molInfo()->getAtomName(j);
                    const auto molType = molecule.get_molInfo()->get_moltype();

                    const auto &pos = molecule.get_molInfo()
                                          ->getAtomPosition(j)
                                          .numerical_value_in(angstrom);
                    const auto x = pos[0];
                    const auto y = pos[1];
                    const auto z = pos[2];

                    const auto vel = molecule.get_molInfo()
                                         ->getAtomVelocity(j)
                                         .numerical_value_in(angstrom / s);
                    const auto velX = vel[0];
                    const auto velY = vel[1];
                    const auto velZ = vel[2];

                    const auto force =
                        molecule.get_molInfo()
                            ->getAtomForce(j)
                            .numerical_value_in(kcal_per_mol / angstrom);
                    const auto forceX = force[0];
                    const auto forceY = force[1];
                    const auto forceZ = force[2];

                    buffer << std::format("{:>5}{}\t", atomName, i + 1);
                    buffer << std::format("{:>5}\t", j.get() + 1);
                    buffer << std::format("{:>5}\t", molType.get());

                    buffer << std::format(
                        "{:15.8f}\t{:15.8f}\t{:15.8f}\t",
                        x,
                        y,
                        z
                    );
                    buffer << std::format(
                        "{:19.8e}\t{:19.8e}\t{:19.8e}\t",
                        velX,
                        velY,
                        velZ
                    );
                    buffer << std::format(
                        "{:15.8f}\t{:15.8f}\t{:15.8f}",
                        forceX,
                        forceY,
                        forceZ
                    );

                    buffer << '\n';
                }
            }
        }

        // Write the buffer to the file
        _replaceFile(buffer.str());
    }
}   // namespace out
