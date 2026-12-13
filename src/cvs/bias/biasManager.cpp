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

#include "cvs/bias/biasManager.hpp"

#include <utility>

#include "cvs/bias/biasFactory.hpp"
#include "units/unit_types.hpp"

namespace cv
{

    /**
     * @brief Constructs a BiasManager with the given CV registry.
     *
     * @param cvRegistry The registry of collective variables to be managed.
     */
    BiasManager::BiasManager(CVRegistry cvRegistry)
        : _cvRegistry(std::move(cvRegistry))
    {
    }

    /**
     * @brief Adds a new bias entry to the manager.
     *
     * @details The bias entry is initialized with the given bias and an initial
     * energy of zero. The bias will be applied to the collective variables
     * during the next call to apply().
     *
     * @param bias A unique pointer to the bias to be added.
     */
    void BiasManager::addBiasEntry(std::unique_ptr<Bias> bias)
    {
        _biasEntries.push_back(
            {.bias    = std::move(bias),
             .energy  = EnergyPerMol::zero(),
             .cvValue = AnyCVValueType{Distance::zero()}}
        );
    }

    /**
     * @brief Applies all biases to the collective variables and returns the
     * total energy.
     *
     * This function iterates over all registered bias entries, applies each
     * bias to the given simulation box, stores the individual bias energies
     * together with the CV values they were computed from, and accumulates
     * the total energy contribution.
     *
     * @param simulationBox The simulation box containing the system state.
     * @return The total energy contribution from all biases.
     */
    EnergyPerMol BiasManager::apply(const molsys::SimulationBox &simulationBox)
    {
        auto totalEnergy = EnergyPerMol::zero();

        for (auto &entry : _biasEntries)
        {
            const auto result  = entry.bias->evaluate(simulationBox);
            entry.energy       = result.energy;
            entry.cvValue      = result.cvValue;
            totalEnergy       += entry.energy;
        }
        return totalEnergy;
    }

}   // namespace cv
