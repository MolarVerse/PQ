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

#include <algorithm>
#include <utility>
#include <variant>

#include "cvs/bias/biasFactory.hpp"
#include "exceptions.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @brief Construct a new Bias Manager object
     *
     * @details takes over the CVs, creates one bias per spec and sets up the
     * CV entries sorted by label. The values of the CVs are not known before
     * the first call of apply() and are zero until then.
     *
     * @param cvs the registry of all CVs of the run
     * @param biasSpecs the specifications of the biases
     *
     * @throws exc::UserInputException if a bias refers to an unknown CV
     */
    BiasManager::BiasManager(
        CVRegistry                cvs,
        std::span<const BiasSpec> biasSpecs
    )
        : _cvs(std::move(cvs))
    {
        _cvEntries.reserve(_cvs.size());
        for (const auto &[label, anyCV] : _cvs)
        {
            std::visit(
                [&]<typename Q>(const CVPtr<Q> &)
                {
                    _cvEntries.push_back(
                        {.label = label, .value = AnyCVValueType{Q::zero()}}
                    );
                },
                anyCV
            );
        }

        std::ranges::sort(
            _cvEntries,
            [](const CVEntry &first, const CVEntry &second)
            { return first.label < second.label; }
        );

        _biasEntries.reserve(biasSpecs.size());
        for (const auto &spec : biasSpecs)
        {
            _biasEntries.push_back(
                {.bias = makeBias(spec, _cvs), .energy = EnergyPerMol::zero()}
            );
        }
    }

    /**
     * @brief Applies all biases to the collective variables and returns the
     * total energy.
     *
     * This function first refreshes the values of all collective variables,
     * then iterates over all registered bias entries, applies each bias to
     * the given simulation box, stores the individual bias energies, and
     * accumulates the total energy contribution.
     *
     * @param simulationBox The simulation box containing the system state.
     * @return The total energy contribution from all biases.
     */
    EnergyPerMol BiasManager::apply(const molsys::SimulationBox &simulationBox)
    {
        _updateCVValues(simulationBox);

        auto totalEnergy = EnergyPerMol::zero();

        for (auto &entry : _biasEntries)
        {
            entry.energy  = entry.bias->apply(simulationBox);
            totalEnergy  += entry.energy;
        }
        return totalEnergy;
    }

    /**
     * @brief Retrieves the CV entry corresponding to the given label.
     *
     * This function searches through the registered CV entries and returns
     * the one matching the specified label. If no matching entry is found,
     * a CVException is thrown.
     *
     * @param label The label of the CV entry to retrieve.
     * @return The CV entry corresponding to the given label.
     */
    const BiasManager::CVEntry &BiasManager::getCVEntry(
        const CVLabel &label
    ) const
    {
        for (const auto &entry : _cvEntries)
        {
            if (entry.label == label)
            {
                return entry;
            }
        }

        throw exc::CVException(
            "CV entry not found for label: " + label.toString()
        );
    }

    /**
     * @brief recalculates the current value of every collective variable
     *
     * @param simulationBox The simulation box containing the system state.
     */
    void BiasManager::_updateCVValues(
        const molsys::SimulationBox &simulationBox
    )
    {
        for (auto &entry : _cvEntries)
        {
            std::visit(
                [&](const auto &cvPtr)
                { entry.value = cvPtr->calculate(simulationBox); },
                _cvs.at(entry.label)
            );
        }
    }
}   // namespace cv
