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
#include <unordered_set>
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
        std::unordered_set<const molsys::Atom *> seen;

        // we need to prepare a virial index list to avoid double-counting atoms
        // if they are equal, as this can happen for VectorAngleCV for example
        for (size_t index = 0; index < _atoms.size(); ++index)
            if (seen.insert(_atoms[index]).second)
                _virialIndices.push_back(index);
    }

    /**
     * @brief Apply the bias force to the atoms and compute the virial.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @param force The force to be applied to the atoms.
     *
     * @return The virial per molecule resulting from the applied forces.
     *
     * @details This function first records the current forces on the atoms,
     * then calls the derived class's _addForces method to apply the bias force.
     * It then computes the virial contribution for each unique atom in the
     * _virialIndices list to avoid double-counting.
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

        for (const auto index : _virialIndices)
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
