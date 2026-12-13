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
#include <span>
#include <vector>

#include "cvs/bias/bias.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvRegistry.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @brief Manages the application of biases to collective variables.
     *
     * @details owns the registry of all collective variables of a run and the
     * list of bias entries. A CV entry holds the label and the most recent
     * value of a CV, a bias entry holds a bias and its most recent energy.
     * apply() refreshes the values of all CVs, applies all biases and returns
     * the total energy contribution. The entries are kept in a deterministic
     * order (CVs sorted by label, biases in the order of their specs), so
     * that output columns are stable.
     */
    class BiasManager
    {
       public:
        struct CVEntry
        {
            CVLabel            label;
            cv::AnyCVValueType value;
        };

        struct BiasEntry
        {
            std::unique_ptr<Bias> bias;
            EnergyPerMol          energy;
        };

       private:
        CVRegistry             _cvs;
        std::vector<CVEntry>   _cvEntries;
        std::vector<BiasEntry> _biasEntries;

       public:
        BiasManager() = default;
        BiasManager(CVRegistry cvs, std::span<const BiasSpec> biasSpecs);

        EnergyPerMol apply(const molsys::SimulationBox &simulationBox);

        [[nodiscard]]
        const CVEntry &getCVEntry(const CVLabel &label) const;

        CONST_GETTER(_cvEntries);
        CONST_GETTER(_biasEntries);

       private:
        void _updateCVValues(const molsys::SimulationBox &simulationBox);
    };
}   // namespace cv

#endif   // CVS__BIAS__BIAS_MANAGER_HPP
