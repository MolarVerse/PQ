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

#ifdef WITH_MPI

#include <algorithm>

#include "simulationBox.hpp"
#include "units/units.hpp"

namespace molsys
{
    /**
     * @brief flattens partial charges of each atom into a single vector of
     * Charges
     *
     * @return std::vector<Charge>
     */
    std::vector<Charge> SimulationBox::flattenPartialCharges() const
    {
        std::vector<Charge> partialCharges;

        auto addPartialCharges = [&partialCharges](auto &atom)
        { partialCharges.push_back(atom->get_partialCharge()); };

        std::ranges::for_each(_atoms, addPartialCharges);

        return partialCharges;
    }

    /**
     * @brief de-flattens positions of each atom from a single vector of Pos
     *
     * @param positions
     */
    void SimulationBox::deFlattenPositions(const std::vector<Pos> &positions)
    {
        size_t index = 0;

        auto setPositions = [&positions, &index](auto &atom)
        {
            Pos3D position;

            position[0] = positions[index++];
            position[1] = positions[index++];
            position[2] = positions[index++];

            atom->set_position(position);
        };

        std::ranges::for_each(_atoms, setPositions);
    }

    /**
     * @brief de-flattens forces of each atom from a single vector of Forces
     *
     * @param forces
     */
    void SimulationBox::deFlattenForces(const std::vector<Force> &forces)
    {
        size_t index = 0;

        auto setForces = [&forces, &index](auto &atom)
        {
            Force3D force;

            force[0] = forces[index++];
            force[1] = forces[index++];
            force[2] = forces[index++];

            atom->set_force(force);
        };

        std::ranges::for_each(_atoms, setForces);
    }
}   // namespace molsys

#endif   // WITH_MPI
