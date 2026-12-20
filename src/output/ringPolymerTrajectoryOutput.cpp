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

#include "ringPolymerTrajectoryOutput.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <ostream>
#include <sstream>

#include "molecule.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace out
{

    /**
     * @brief write the header of the beads trajectory file
     *
     * @details number of atoms is multiplied by the number of beads - box
     * dimensions and angles are the same for all beads
     *
     * @param simulationBox the simulation box to write the header for
     * @param nBeads number of ring polymer beads
     */
    void RingPolymerTrajectoryOutput::writeHeader(
        const molsys::SimulationBox &simulationBox,
        size_t                       nBeads
    )
    {
        const auto &dimensions = simulationBox.getBoxDimensions();
        const auto &angles     = simulationBox.getBoxAngles();

        _getFilePointerAndOpen() << std::format(
            "{}  {} {} {}  {} {} {}\n",
            simulationBox.getNumberOfAtoms() * nBeads,
            dimensions[0].numerical_value_in(angstrom),
            dimensions[1].numerical_value_in(angstrom),
            dimensions[2].numerical_value_in(angstrom),
            angles[0].numerical_value_in(deg),
            angles[1].numerical_value_in(deg),
            angles[2].numerical_value_in(deg)
        );
    }

    /**
     * @brief write the xyz file for all beads
     *
     * @param beads
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void RingPolymerTrajectoryOutput::writeXyz(
        const std::vector<molsys::SimulationBox> &beads,
        size_t                                    step,
        bool                                      includeMetadata
    )
    {
        std::ostringstream buffer;

        const auto nBeads = beads.size();

        writeHeader(beads[0], nBeads);
        _writeComment(step, includeMetadata);

        for (size_t i = 0; i < nBeads; ++i)
        {
            for (const auto &molecule : beads[i].getMolViews())
            {
                const auto nAtoms = molecule.get_molInfo()->getNumberOfAtoms();
                for (MolecularAtomIndex j{0}; j.get() < nAtoms; ++j)
                {
                    const auto atomName =
                        molecule.get_molInfo()->getAtomName(j);
                    const auto x = molecule.get_molInfo()
                                       ->getAtomPosition(j)[0]
                                       .numerical_value_in(angstrom);
                    const auto y = molecule.get_molInfo()
                                       ->getAtomPosition(j)[1]
                                       .numerical_value_in(angstrom);
                    const auto z = molecule.get_molInfo()
                                       ->getAtomPosition(j)[2]
                                       .numerical_value_in(angstrom);

                    buffer << std::format("{:>5}{}\t", atomName, i + 1);

                    buffer << std::format("{:15.8f}\t", x);
                    buffer << std::format("{:15.8f}\t", y);
                    buffer << std::format("{:15.8f}\n", z);
                }
            }
        }

        // Write the buffer to the file
        _getFilePointerAndOpen() << buffer.str();
        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief write the velocity file for all beads
     *
     * @param beads
     * @param step
     * @param includeMetadata
     */
    void RingPolymerTrajectoryOutput::writeVelocities(
        const std::vector<molsys::SimulationBox> &beads,
        size_t                                    step,
        bool                                      includeMetadata
    )
    {
        std::ostringstream buffer;

        const auto nBeads = beads.size();

        writeHeader(beads[0], nBeads);
        _writeComment(step, includeMetadata);

        for (size_t i = 0; i < nBeads; ++i)
        {
            for (const auto &molecule : beads[i].getMolViews())
            {
                const auto nAtoms = molecule.get_molInfo()->getNumberOfAtoms();

                for (MolecularAtomIndex j{0}; j.get() < nAtoms; ++j)
                {
                    const auto atomName =
                        molecule.get_molInfo()->getAtomName(j);
                    const auto vel = molecule.get_molInfo()
                                         ->getAtomVelocity(j)
                                         .numerical_value_in(angstrom / s);
                    const auto velX = vel[0];
                    const auto velY = vel[1];
                    const auto velZ = vel[2];

                    buffer << std::format("{:>5}{}\t", atomName, i + 1);

                    buffer << std::format("{:20.8e}\t", velX);
                    buffer << std::format("{:20.8e}\t", velY);
                    buffer << std::format("{:20.8e}\n", velZ);
                }
            }
        }

        // Write the buffer to the file
        _getFilePointerAndOpen() << buffer.str();
        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief write the force file for all beads
     *
     * @param beads
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void RingPolymerTrajectoryOutput::writeForces(
        const std::vector<molsys::SimulationBox> &beads,
        size_t                                    step,
        bool                                      includeMetadata
    )
    {
        std::ostringstream buffer;

        writeHeader(beads[0], beads.size());

        Force totalForce = Force::zero();
        std::ranges::for_each(
            beads,
            [&totalForce](auto &bead)
            { totalForce += bead.calculateTotalForce(); }
        );

        _writeForceComment(
            step,
            totalForce.numerical_value_in(kcal_per_mol / angstrom),
            includeMetadata
        );

        for (size_t i = 0; i < beads.size(); ++i)
        {
            for (const auto &molecule : beads[i].getMolViews())
            {
                const auto nAtoms = molecule.get_molInfo()->getNumberOfAtoms();

                for (MolecularAtomIndex j{0}; j.get() < nAtoms; ++j)
                {
                    const auto atomName =
                        molecule.get_molInfo()->getAtomName(j);
                    const auto forceX =
                        molecule.get_molInfo()->getAtomForce(j)[0];
                    const auto forceY =
                        molecule.get_molInfo()->getAtomForce(j)[1];
                    const auto forceZ =
                        molecule.get_molInfo()->getAtomForce(j)[2];

                    buffer << std::format("{:>5}{}\t", atomName, i + 1);

                    buffer << std::format(
                        "{:15.8f}\t",
                        forceX.numerical_value_in(kcal_per_mol / angstrom)
                    );
                    buffer << std::format(
                        "{:15.8f}\t",
                        forceY.numerical_value_in(kcal_per_mol / angstrom)
                    );
                    buffer << std::format(
                        "{:15.8f}\n",
                        forceZ.numerical_value_in(kcal_per_mol / angstrom)
                    );
                }
            }
        }

        // Write the buffer to the file
        _getFilePointerAndOpen() << buffer.str();
        _getFilePointerAndOpen() << std::flush;
    }

    /**
     * @brief write the charge file for all beads
     *
     * @param beads
     * @param step
     * @param includeMetadata whether to include metadata in the comment
     */
    void RingPolymerTrajectoryOutput::writeCharges(
        const std::vector<molsys::SimulationBox> &beads,
        size_t                                    step,
        bool                                      includeMetadata
    )
    {
        std::ostringstream buffer;

        writeHeader(beads[0], beads.size());
        _writeComment(step, includeMetadata);

        for (size_t i = 0; i < beads.size(); ++i)
        {
            for (const auto &molecule : beads[i].getMolViews())
            {
                for (const auto &atom : molecule.get_atoms())
                {
                    const auto charge =
                        atom->get_qmCharge().value_or(atom->get_partialCharge()
                        );

                    buffer << std::format("{:>5}{}\t", atom->get_name(), i + 1);
                    buffer << std::format(
                        "{:15.8f}\n",
                        charge.numerical_value_in(elementary_charge)
                    );
                    buffer << std::flush;
                }
            }
        }

        // Write the buffer to the file
        _getFilePointerAndOpen() << buffer.str();
        _getFilePointerAndOpen() << std::flush;
    }
}   // namespace out
