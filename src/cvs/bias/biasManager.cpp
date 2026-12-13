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
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvs/bias/biasFactory.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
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
     * @param physicalData The physical data associated with the system.
     */
    void BiasManager::apply(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData
    )
    {
        auto totalEnergy = EnergyPerMol::zero();
        auto virial      = VirialPerMol::zero();

        for (auto &entry : _biasEntries)
        {
            virial      += _applyBias(entry, simulationBox);
            totalEnergy += entry.energy;
        }

        physicalData.set_biasEnergy(totalEnergy);
        physicalData.addVirial(virial);
    }

    /**
     * @brief applies a single bias and returns its virial contribution
     *
     * @details stores energy and CV value in the entry. The virial
     * sum_i r_i (x) F_i is built from the change of the forces on the atoms of
     * the CV caused by this bias. As the bias forces sum up to zero, the
     * positions are taken relative to the first atom of the CV with the
     * minimum image convention, which makes the result independent of the
     * periodic wrapping of the atoms. It is the atomic virial, like the one
     * of the force calculation; the intramolecular correction of the molecular
     * virial is calculated afterwards from all forces including the bias.
     *
     * @note the minimum image is taken with respect to the first atom, so the
     * atoms of a CV must be closer than half a box length to it
     *
     * @param entry the bias entry to apply
     * @param simulationBox the simulation box containing the system state
     * @return VirialPerMol virial contribution of the bias
     */
    VirialPerMol BiasManager::_applyBias(
        BiasEntry                   &entry,
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto &atoms = std::visit(
            [](const auto &cvPtr) -> const auto &
            { return cvPtr->get_atoms(); },
            _cvRegistry.at(entry.bias->getCVLabel())
        );

        std::vector<Force3D> oldForces;
        oldForces.reserve(atoms.size());
        for (const auto *atom : atoms)
        {
            oldForces.push_back(atom->getForce());
        }

        const auto result = entry.bias->evaluate(simulationBox);
        entry.energy      = result.energy;
        entry.cvValue     = result.cvValue;

        auto virial = VirialPerMol::zero();

        for (size_t index = 1; index < atoms.size(); ++index)
        {
            auto dPosition =
                atoms[index]->getPosition() - atoms[0]->getPosition();
            simulationBox.applyPBC(dPosition);

            const auto dForce = atoms[index]->getForce() - oldForces[index];

            virial += tensorProduct(dPosition, dForce);
        }

        return virial;
    }

}   // namespace cv
