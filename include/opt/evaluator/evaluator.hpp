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

#ifndef OPT__EVALUATOR__EVALUATOR_HPP
#define OPT__EVALUATOR__EVALUATOR_HPP

#include <mstd/types.hpp>

#include "celllist.hpp"
#include "constraints.hpp"
#include "forceFieldClass.hpp"
#include "hessianBuilder.hpp"
#include "physicalData.hpp"
#include "potential.hpp"

struct Settings;

namespace intraNonBonded
{
    class IntraNonBonded;
}   // namespace intraNonBonded

namespace opt
{
    /**
     * @class Evaluator
     *
     * @brief Base class for all evaluators (e.g. MM, QM, ...)
     *        Evaluators are used to evaluate forces/hessians
     *
     */
    class Evaluator
    {
       private:
        mstd::ConstRef<Settings> _settings;

       public:
        explicit Evaluator(const Settings& settings);
        virtual ~Evaluator();

        virtual void evaluate(
            physicalData::PhysicalData&     physicalData,
            molsys::SimulationBox&          simulationBox,
            intraNonBonded::IntraNonBonded& intraNonBonded,
            const pot::Potential&           potential,
            molsys::CellList&               cellList,
            ff::ForceField&                 forceField
        ) = 0;

        [[nodiscard]] virtual bool    supportsAnalyticHessian() const;
        [[nodiscard]] virtual Hessian calculateAnalyticHessian();

       protected:
        [[nodiscard]]
        const Settings& _getSettings() const;
    };

}   // namespace opt

#endif   // OPT__EVALUATOR__EVALUATOR_HPP
