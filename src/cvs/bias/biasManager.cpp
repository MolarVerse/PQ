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

    namespace
    {
        /**
         * @brief the current value of a CV of any value type
         */
        AnyCVValueType calculateValue(
            const AnyCV                 &cv,
            const molsys::SimulationBox &simulationBox
        )
        {
            return std::visit(
                [&](const auto &cvPtr)
                { return AnyCVValueType{cvPtr->calculate(simulationBox)}; },
                cv
            );
        }

        /**
         * @brief zero in the value type of a CV, the value of an entry until
         * the first calculation
         */
        AnyCVValueType zeroValue(const AnyCV &cv)
        {
            return std::visit(
                []<typename Q>(const CVPtr<Q> & /*cvPtr*/)
                { return AnyCVValueType{Q::zero()}; },
                cv
            );
        }
    }   // namespace

    /**
     * @brief Constructs a BiasManager with the given CV registry.
     *
     * @param cvRegistry The registry of collective variables to be managed.
     * @param cvSpecs The specifications the registry was made from. They give
     * the order of the CV entries, which the registry does not know.
     */
    BiasManager::BiasManager(
        CVRegistry              cvRegistry,
        std::span<const CVSpec> cvSpecs
    )
        : _cvRegistry(std::move(cvRegistry))
    {
        _cvEntries.reserve(cvSpecs.size());

        for (const auto &spec : cvSpecs)
        {
            _cvEntries.push_back(
                {.label = spec.label,
                 .value = zeroValue(_cvRegistry.at(spec.label))}
            );
        }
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
            {.bias = std::move(bias), .energy = EnergyPerMol::zero()}
        );
    }

    /**
     * @brief Calculates all collective variables and applies all biases.
     *
     * This function updates the values of all CVs, also of those without a
     * bias, applies each bias to the given simulation box, stores the
     * individual bias energies, and adds the total energy and the virial to
     * the physical data.
     *
     * @param simulationBox The simulation box containing the system state.
     * @param physicalData The physical data associated with the system.
     */
    void BiasManager::apply(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData
    )
    {
        CVCacheManager cvCacheManager(_cvRegistry);

        _updateCVValues(simulationBox);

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
     * @brief calculates the current values of all collective variables
     *
     * @param simulationBox the simulation box containing the system state
     */
    void BiasManager::_updateCVValues(
        const molsys::SimulationBox &simulationBox
    )
    {
        for (auto &entry : _cvEntries)
        {
            entry.value =
                calculateValue(_cvRegistry.at(entry.label), simulationBox);
        }
    }

    /**
     * @brief applies a single bias and returns its virial contribution
     *
     * @details stores the energy in the entry. The virial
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
            oldForces.push_back(atom->get_force());
        }

        entry.energy = entry.bias->evaluate(simulationBox);

        auto virial = VirialPerMol::zero();

        for (size_t index = 1; index < atoms.size(); ++index)
        {
            auto dPosition =
                atoms[index]->get_position() - atoms[0]->get_position();
            simulationBox.applyPBC(dPosition);

            const auto dForce = atoms[index]->get_force() - oldForces[index];

            virial += tensorProduct(dPosition, dForce);
        }

        return virial;
    }

    /**
     * @brief Constructs a CVCacheManager with the given CV registry reference.
     *
     * @param cvRegistry Reference to the CV registry to be used by the cache
     * manager.
     */
    CVCacheManager::CVCacheManager(CVRegistry &cvRegistry)
        : _cvRegistry(cvRegistry)
    {
        _clearCache();
    }

    /**
     * @brief Destructs the CVCacheManager.
     *
     * @details This destructor is responsible for any necessary cleanup
     * related to the CV cache management. Currently, it relies on the default
     * behavior provided by the compiler.
     */
    CVCacheManager::~CVCacheManager() { _clearCache(); }

    /**
     * @brief Clears the cache of all collective variables in the registry.
     *
     * @details This function iterates over all entries in the CV registry and
     * invokes the clearCache() method on each collective variable.
     */
    void CVCacheManager::_clearCache()
    {
        for (auto &[label, cvEntry] : _cvRegistry.get())
        {
            std::visit([](auto &cvPtr) { cvPtr->clearCache(); }, cvEntry);
        }
    }
}   // namespace cv
