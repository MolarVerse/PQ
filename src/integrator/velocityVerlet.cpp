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

#include "velocityVerlet.hpp"

#include "globalTimer.hpp"
#include "simulationBox.hpp"

namespace integrator
{
    /**
     * @brief applies first half step of velocity verlet algorithm
     *
     * @param simulationBox the simulation box containing the atoms and
     * molecules
     * @param timeStep the integration time step used for velocity updates
     */
    void VelocityVerlet::firstStep(
        molsys::SimulationBox &simulationBox,
        const Time            &timeStep
    )
    {
        auto _ =
            scopedTimer(TimerId::Integrator, "Velocity Verlet - First Step");

        auto integrate = [&simulationBox, &timeStep](auto &atom)
        {
            integrateVelocities(atom.get(), timeStep);
            integratePositions(atom.get(), simulationBox, timeStep);
        };

        std::ranges::for_each(simulationBox.get_atoms(), integrate);

        const auto box = simulationBox.get_box();

        auto calculateCOM = [&box](auto &molecule)
        {
            molecule.calculateCenterOfMass(*box);
            molecule.setAtomForcesToZero();
        };

        std::ranges::for_each(simulationBox.get_molecules(), calculateCOM);
    }

    /**
     * @brief applies second half step of velocity verlet algorithm
     *
     * @param simulationBox the simulation box containing the atoms and
     * molecules
     * @param timeStep the integration time step used for velocity updates
     */
    void VelocityVerlet::secondStep(
        molsys::SimulationBox &simulationBox,
        const Time            &timeStep
    )
    {
        auto _ =
            scopedTimer(TimerId::Integrator, "Velocity Verlet - Second Step");

        std::ranges::for_each(
            simulationBox.get_atoms(),
            [&timeStep](const auto &atom)
            { integrateVelocities(atom.get(), timeStep); }
        );
    }

}   // namespace integrator
