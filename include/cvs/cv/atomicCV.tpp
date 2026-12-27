#ifndef CVS__CV__ATOMIC_CV_TPP
#define CVS__CV__ATOMIC_CV_TPP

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

    template <typename Q, typename Cache>
    VirialPerMol AtomicCV<Q, Cache>::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const ForceFor<Q>           &force
    ) const
    {
        std::vector<Force3D> forcesPerAtom;
        forcesPerAtom.reserve(_atoms.size());
        for (const auto *atom : _atoms)
            forcesPerAtom.push_back(atom->get_force());

        _addForces(simulationBox, force);

        auto virial = VirialPerMol::zero();

        for (size_t index = 1; index < _atoms.size(); ++index)
        {
            auto dPosition =
                _atoms[index]->get_position() - _atoms[0]->get_position();
            simulationBox.applyPBC(dPosition);

            const auto dForce =
                _atoms[index]->get_force() - forcesPerAtom[index];

            virial += tensorProduct(dPosition, dForce);
        }

        return virial;
    }

}   // namespace cv

#endif   // CVS__CV__ATOMIC_CV_TPP
