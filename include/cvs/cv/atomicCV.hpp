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

#ifndef CVS__CV__ATOMIC_CV_HPP
#define CVS__CV__ATOMIC_CV_HPP

#include "cvs/cv/cachedCollectiveVariable.hpp"

namespace cv
{

    /**
     * @class AtomicCV
     *
     * @brief A collective variable defined over a fixed set of atoms.
     *
     * @details Inherits from CachedCollectiveVariable and observes/mutates
     * the positions and forces of the specified atoms. The atoms are
     * non-owning pointers, with ownership managed elsewhere (e.g., by
     * SimulationBox or Molecule).
     */
    template <typename Q, typename Cache = Q>
    class AtomicCV : public CachedCollectiveVariable<Q, Cache>
    {
       private:
        std::vector<molsys::Atom *> _atoms;
        std::vector<size_t>         _virialIndices;

       public:
        AtomicCV(
            const CVLabel                     &cvLabel,
            const CVSettings                  &cvSettings,
            const std::vector<molsys::Atom *> &atoms
        );

        [[nodiscard]]
        VirialPerMol applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const ForceFor<Q>           &force
        ) const override;

        CONST_GETTER(_atoms);

       protected:
        /**
         * @brief Add the computed force to the atoms of this AtomicCV
         *
         * @param simulationBox the simulation box containing the atoms
         * @param force the force to be applied to the atoms
         */
        virtual void _addForces(
            const molsys::SimulationBox &simulationBox,
            const ForceFor<Q>           &force
        ) const = 0;
    };

}   // namespace cv

#ifndef CVS__CV__ATOMIC_CV_TPP
#include "atomicCV.tpp"
#endif   // CVS__CV__ATOMIC_CV_TPP

#endif   // CVS__CV__ATOMIC_CV_HPP
