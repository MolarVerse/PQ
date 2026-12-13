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

#ifndef CVS__BIAS__BIAS_MANAGER_HPP
#define CVS__BIAS__BIAS_MANAGER_HPP

#include <memory>
#include <mstd/utils/members.hpp>
#include <vector>

#include "cvs/bias/bias.hpp"
#include "cvs/cv/cvRegistry.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace cv
{
    class BiasSpecManager;
    class CVSpecManager;

    /**
     * @brief Manages the application of biases to collective variables.
     *
     * @details owns the registry of all collective variables of a run (the
     * biases only observe them) and the list of bias entries. A bias entry
     * holds a bias, its most recent energy and the value of its collective
     * variable the energy was computed from. apply() applies all biases and
     * returns the total energy contribution. The entries are kept in the
     * order of the bias specs, so that output columns are stable.
     */
    class BiasManager
    {
       public:
        struct BiasEntry
        {
            std::unique_ptr<Bias> bias;
            EnergyPerMol          energy;
            AnyCVValueType        cvValue;
        };

       private:
        CVRegistry             _cvRegistry;
        std::vector<BiasEntry> _biasEntries;

       public:
        explicit BiasManager(CVRegistry cvRegistry);

        void apply(
            const molsys::SimulationBox &simulationBox,
            physicalData::PhysicalData  &physicalData
        );
        void addBiasEntry(std::unique_ptr<Bias> bias);

        CONST_GETTER(_biasEntries);
        CONST_GETTER(_cvRegistry);

       private:
        [[nodiscard]] VirialPerMol _applyBias(
            BiasEntry                   &entry,
            const molsys::SimulationBox &simulationBox
        ) const;
    };
}   // namespace cv

#endif   // CVS__BIAS__BIAS_MANAGER_HPP
