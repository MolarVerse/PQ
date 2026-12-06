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
#include "cvs/cv/cvRegistry.hpp"
#include "cvs/cv/cvSpec.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @brief build one CV from its spec
     *
     * @details resolves the 1-based global atom indices against the box,
     * checks the atom count of the CV type and constructs the CV. The CV
     * keeps references to the box's atoms, so it must only be used together
     * with exactly this box (SimulationBox::copy creates new atoms).
     *
     * @throws exc::UserInputException on an out-of-range atom index or a
     * wrong number of atoms
     */
    [[nodiscard]]
    AnyCV makeCV(
        const CVSpec                &spec,
        const molsys::SimulationBox &simulationBox
    );

    /**
     * @brief build all CVs of a run
     *
     * @throws exc::UserInputException on a duplicate label or any error of
     * makeCV
     */
    [[nodiscard]]
    CVRegistry makeCVs(
        std::span<const CVSpec>      specs,
        const molsys::SimulationBox &simulationBox
    );

    /**
     * @brief build one bias referring to a CV of the registry by label
     *
     * @details the returned bias observes the CV; the registry must outlive
     * it
     *
     * @throws exc::UserInputException if the label is unknown
     * @throws exc::InternalException if the spec and the CV disagree on the
     * value type (the parser guarantees they do not)
     */
    [[nodiscard]]
    std::unique_ptr<Bias> makeBias(const BiasSpec &spec, const CVRegistry &cvs);

}   // namespace cv

#endif   // CVS__BIAS__BIAS_FACTORY_HPP
