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

#ifndef CVS__CV__ATOMIC_CV_TPP
#define CVS__CV__ATOMIC_CV_TPP

#include <array>
#include <vector>

#include "atom.hpp"
#include "cvs/cv/atomicCV.hpp"
#include "cvs/cv/cachedCollectiveVariable.hpp"
#include "simulationBox.hpp"

namespace cv
{

    /**
     * @brief Constructor for AtomicCV.
     *
     * @param cvLabel The label identifying this collective variable.
     * @param cvSettings The settings/configuration for this collective
     * variable.
     * @param atoms The fixed set of atoms this collective variable observes.
     *
     * @details Initializes the base CachedCollectiveVariable with the provided
     * label and settings, and stores the non-owning pointers to the specified
     * atoms.
     */
    template <typename Q, typename Cache>
    AtomicCV<Q, Cache>::AtomicCV(
        const CVLabel                     &cvLabel,
        const CVSettings                  &cvSettings,
        const std::vector<molsys::Atom *> &atoms
    )
        : CachedCollectiveVariable<Q, Cache>(cvLabel, cvSettings), _atoms(atoms)
    {
    }

    /**
     * @brief Apply the bias force and return its virial
     *
     * @details The virial is the sum over the atoms of the minimum image
     * distance to the first atom times the force the bias added to the atom.
     * The forces of the atoms before the bias are kept on the stack for up to
     * stackAtoms atoms (all CVs but large groups), so a call does not allocate.
     *
     * @param simulationBox The simulation box containing the atoms
     * @param force The derivative of the energy with respect to the CV
     * @return VirialPerMol the virial of the bias force
     */
    template <typename Q, typename Cache>
    VirialPerMol AtomicCV<Q, Cache>::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const ForceFor<Q>           &force
    ) const
    {
        constexpr size_t nStackForces = 3;

        // the force of the first atom is not needed, entry i is atom i + 1
        std::array<Force3D, nStackForces> stackForces;
        std::vector<Force3D>              heapForces;
        Force3D                          *forcesBefore = stackForces.data();

        if (_atoms.size() > nStackForces + 1)
        {
            heapForces.resize(_atoms.size() - 1);
            forcesBefore = heapForces.data();
        }

        for (size_t index = 1; index < _atoms.size(); ++index)
        {
            forcesBefore[index - 1] = _atoms[index]->get_force();
        }

        _addForces(simulationBox, force);

        auto virial = VirialPerMol::zero();

        for (size_t index = 1; index < _atoms.size(); ++index)
        {
            auto dPosition =
                _atoms[index]->get_position() - _atoms[0]->get_position();
            simulationBox.applyPBC(dPosition);

            const auto dForce =
                _atoms[index]->get_force() - forcesBefore[index - 1];

            virial += tensorProduct(dPosition, dForce);
        }

        return virial;
    }

}   // namespace cv

#endif   // CVS__CV__ATOMIC_CV_TPP
