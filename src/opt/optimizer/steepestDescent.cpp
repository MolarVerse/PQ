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

#include "steepestDescent.hpp"

#include "simulationBox.hpp"
#include "units/units.hpp"

namespace opt
{

    /**
     * @brief get the maximum history length
     *
     * @return size_t
     */
    size_t SteepestDescent::getMaxHistoryLength() const
    {
        return _maxHistoryLength;
    }

    /**
     * @brief update the optimizer
     *
     * @param learningRate The learning rate to be used for the update step.
     * @param simulationBox The simulation box containing the atoms to be
     * updated during this optimization step.
     */
    void SteepestDescent::update(
        double learningRate,
        size_t /* totalSteps*/,
        molsys::SimulationBox& simulationBox
    )
    {
        const auto& atoms = simulationBox.get_atoms();

        // we need here this special handling as the learning rate dimension
        // differs depending on the type of optimizer
        const auto learningRateQuantity =
            learningRate / kcal_per_mol * angstrom2;

        for (const auto& atom : atoms)
        {
            const auto force = atom->get_force();
            const auto pos   = atom->get_position();

            auto pos_new = pos + learningRateQuantity * force;
            simulationBox.applyPBC(pos_new);

            atom->set_positionOld(pos);
            atom->set_position(pos_new);
        }
    }

}   // namespace opt
