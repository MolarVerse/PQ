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

#ifndef OPT__OPTIMIZER__STEEPEST_DESCENT_HPP
#define OPT__OPTIMIZER__STEEPEST_DESCENT_HPP

#include "optimizer.hpp"

namespace opt
{
    /**
     * @class SteepestDescent
     *
     * @brief Steepest Descent optimizer
     *
     */
    class SteepestDescent : public Optimizer
    {
       private:
        constexpr static size_t _maxHistoryLength = 2;

       public:
        SteepestDescent()           = default;
        ~SteepestDescent() override = default;

        [[nodiscard]] size_t getMaxHistoryLength() const override;

        void update(
            double learningRate,
            size_t /*step*/,
            molsys::SimulationBox& simulationBox
        ) override;
    };

}   // namespace opt

#endif   // OPT__OPTIMIZER__STEEPEST_DESCENT_HPP
