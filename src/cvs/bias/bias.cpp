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

#include "cvs/bias/bias.hpp"

namespace cv
{
    /**
     * @brief Apply the bias to the given simulation box and return the
     * resulting energy per mol.
     *
     * This function internally calls the evaluate method and extracts the
     * energy component.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     * @return EnergyPerMol The energy contribution from this bias.
     */
    EnergyPerMol Bias::apply(const molsys::SimulationBox& simulationBox)
    {
        return evaluate(simulationBox).energy;
    }
}   // namespace cv
