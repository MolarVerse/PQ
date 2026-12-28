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

class TestBiasFactory;

namespace cv
{

    /**
     * @brief Factory class for creating Bias objects and managing CV
     * construction
     *
     * @details All methods are static and intended to be used without
     * instantiating the class. The factory handles the creation of Bias objects
     * based on BiasSpec and manages the construction of CVs, including
     * resolving dependencies and handling pending CVs.
     */
    class BiasFactory
    {
       public:
        [[nodiscard]]
        static std::unique_ptr<Bias> makeBias(
            const BiasSpec   &spec,
            const CVRegistry &cvs
        );

        [[nodiscard]]
        static CVRegistry makeCVs(
            std::span<const CVSpec>      specs,
            const molsys::SimulationBox &simulationBox
        );

       private:
        [[nodiscard]]
        static std::optional<AnyCV> _makeCV(
            const CVSpec                &spec,
            const molsys::SimulationBox &simulationBox,
            std::vector<CVSpec>         &pendingSpecs
        );

        static void _addToRegistry(
            CVRegistry    &cvs,
            const CVLabel &label,
            AnyCV        &&cv
        );

        [[nodiscard]]
        static bool _dependenciesExist(
            const CVSpec     &spec,
            const CVRegistry &cvs
        );

        static void _addPendingCVs(
            std::vector<CVSpec> pendingSpecs,
            CVRegistry         &cvs
        );

        [[nodiscard]]
        static AnyCV _makePendingCV(const CVSpec &spec, CVRegistry &cvRegistry);

        static void _checkNumberOfAtoms(const CVSpec &spec, std::size_t nAtoms);

        [[nodiscard]]
        static std::vector<molsys::Atom *> _resolveAtoms(
            const CVSpec                       &spec,
            const std::vector<GlobalAtomIndex> &atomIndices,
            const molsys::SimulationBox        &simulationBox
        );

        template <IsSimpleCV CV>
        [[nodiscard]]
        static std::unique_ptr<CV> _makeAtomicCVOf(
            const CVSpec                &spec,
            const molsys::SimulationBox &simulationBox
        );

        [[nodiscard]]
        static bool _canBePendingCV(const CVSpec &spec);

        template <template <typename> class CVTemplate>
        [[nodiscard]]
        static AnyCV _makeCVOfCV(
            const CVSpec     &spec,
            const CVRegistry &registry
        );

        friend class ::TestBiasFactory;
    };

}   // namespace cv

#endif   // CVS__BIAS__BIAS_FACTORY_HPP
