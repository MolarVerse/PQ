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
#include <span>
#include <vector>

#include "cvs/bias/bias.hpp"
#include "cvs/cv/cvRegistry.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "strongTypes.hpp"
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
    /**
     * @brief Manages the caching of collective variable values.
     *
     * @details This class is responsible for clearing the cv caches
     */
    class CVCacheManager
    {
       private:
        mstd::Ref<CVRegistry> _cvRegistry;

       public:
        explicit CVCacheManager(CVRegistry &cvRegistry);
        ~CVCacheManager();

       private:
        void _clearCache();
    };

    /**
     * @brief Manages the application of biases to collective variables.
     *
     * @details owns the registry of all collective variables of a run (the
     * biases only observe them), the list of CV entries and the list of bias
     * entries. A CV entry holds the label and the most recent value of a
     * collective variable, whether it carries a bias or not. A bias entry holds
     * a bias and its most recent energy. apply() updates all of them. The
     * entries are kept in the order of the CV and bias specs, so that output
     * columns are stable.
     */
    class BiasManager
    {
       public:
        struct CVEntry
        {
            CVLabel        label;
            AnyCVValueType value;
        };

        struct BiasEntry
        {
            std::unique_ptr<Bias> bias;
            EnergyPerMol          energy;
        };

       private:
        CVRegistry             _cvRegistry;
        std::vector<CVEntry>   _cvEntries;
        std::vector<BiasEntry> _biasEntries;

       public:
        BiasManager() = default;
        BiasManager(CVRegistry cvRegistry, std::span<const CVSpec> cvSpecs);

        void apply(
            const molsys::SimulationBox &simulationBox,
            physicalData::PhysicalData  &physicalData
        );
        void addBiasEntry(std::unique_ptr<Bias> bias);

        CONST_GETTER(_cvEntries);
        CONST_GETTER(_biasEntries);
        CONST_GETTER(_cvRegistry);

       private:
        void _updateCVValues(const molsys::SimulationBox &simulationBox);

        [[nodiscard]]
        static VirialPerMol _applyBias(
            BiasEntry                   &entry,
            const molsys::SimulationBox &simulationBox
        );
    };
}   // namespace cv

#endif   // CVS__BIAS__BIAS_MANAGER_HPP
