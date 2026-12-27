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

#ifndef CVS__BIAS__BIAS_FACTORY_HPP
#define CVS__BIAS__BIAS_FACTORY_HPP

#include <memory>
#include <span>

#include "cvs/bias/bias.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/collectiveVariable.hpp"
#include "cvs/cvInfo/cvAliases.hpp"
#include "cvs/cvInfo/cvSpec.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    [[nodiscard]]
    std::optional<AnyCV> makeCV(
        const CVSpec                &spec,
        const molsys::SimulationBox &simulationBox,
        std::vector<CVSpec>         &pendingSpecs
    );

    void addPendingCVs(
        const std::vector<CVSpec> &pendingSpecs,
        CVRegistry                &cvs
    );

    [[nodiscard]]
    CVRegistry makeCVs(
        std::span<const CVSpec>      specs,
        const molsys::SimulationBox &simulationBox
    );

    [[nodiscard]]
    AnyCV makePendingCV(const CVSpec &spec, CVRegistry &cvRegistry);

    [[nodiscard]] std::unique_ptr<Bias> makeBias(
        const BiasSpec   &spec,
        const CVRegistry &cvs
    );

}   // namespace cv

#endif   // CVS__BIAS__BIAS_FACTORY_HPP
