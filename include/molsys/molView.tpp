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

#ifndef MOLSYS__MOL_VIEW_TPP
#define MOLSYS__MOL_VIEW_TPP

#include "atom.hpp"
#include "atomView.hpp"
#include "box.hpp"
#include "collectionUtilities.hpp"
#include "molView.hpp"
#include "molecule.hpp"
#include "molsysUtils.hpp"
#include "views.hpp"

namespace molsys
{
    /**
     * @brief Construct a new BasicMolView object
     *
     * @tparam Const A boolean template parameter that determines whether the
     * view is const or non-const.
     * @param mol The molecule to create a view for
     * @param atoms A span of atoms corresponding to the molecule
     */
    template <bool Const>
    BasicMolView<Const>::BasicMolView(MolT &mol, std::span<AtomT> atoms)
        : _molInfo{&mol}, _atoms{atoms}
    {
    }

    /**
     * @brief returns the number of unique atom types in the molecule
     *
     * @return size_t
     */
    template <bool Const>
    size_t BasicMolView<Const>::getNumberOfAtomTypes() const
    {
        std::vector<ExtAtomType> extAtomTypes;

        const auto fill                = std::back_inserter(extAtomTypes);
        auto       getExternalAtomType = [](const auto &atom)
        { return atom.get_externalAtomType(); };

        std::ranges::transform(_atoms, fill, getExternalAtomType);

        return utilities::getUniqueElements(extAtomTypes).size();
    }

    /**
     * @brief returns the molecular mass of the molecule
     *
     * @return Mass
     */
    template <bool Const>
    Mass BasicMolView<Const>::getMolMass() const
    {
        return std::accumulate(
            _atoms.begin(),
            _atoms.end(),
            Mass::zero(),
            [](Mass sum, const auto &atom) { return sum + atom.get_mass(); }
        );
    }

    /**
     * @brief returns the atom name of the atom by index
     *
     * @param index
     * @return std::string
     */
    template <bool Const>
    std::string BasicMolView<Const>::getAtomName(MolecularAtomIndex index) const
    {
        return _atoms[index.get()].get_name();
    }

    /**
     * @brief returns the internal global vdw type of the atom by index
     *
     * @param index
     * @return VdwType
     */
    template <bool Const>
    VdwType BasicMolView<Const>::getInternalGlobalVDWType(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_internalGlobalVDWType();
    }

    /**
     * @brief returns the position of the atom by index
     *
     * @param index
     * @return const Pos3D&
     */
    template <bool Const>
    const Pos3D &BasicMolView<Const>::getAtomPosition(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_position();
    }

    /**
     * @brief returns the positions of all atoms
     *
     * @return std::vector<Pos3D>
     */
    template <bool Const>
    std::vector<Pos3D> BasicMolView<Const>::getAtomPositions() const
    {
        std::vector<Pos3D> positions;
        positions.reserve(_atoms.size());
        for (const auto &atom : _atoms)
            positions.push_back(atom.get_position());

        return positions;
    }

    /**
     * @brief returns the velocity of the atom by index
     *
     * @param index
     * @return const Vel3D&
     */
    template <bool Const>
    const Vel3D &BasicMolView<Const>::getAtomVelocity(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_velocity();
    }

    /**
     * @brief returns the force of the atom by index
     *
     * @param index
     * @return const Force3D&
     */
    template <bool Const>
    const Force3D &BasicMolView<Const>::getAtomForce(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_force();
    }

    /**
     * @brief returns the shift force of the atom by index
     *
     * @param index
     * @return const ShiftForce3D&
     */
    template <bool Const>
    const ShiftForce3D &BasicMolView<Const>::getAtomShiftForce(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_shiftForce();
    }

    /**
     * @brief returns the atomic number of the atom by index
     *
     * @param index
     * @return AtomNumber
     */
    template <bool Const>
    AtomNumber BasicMolView<Const>::getAtomicNumber(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()].get_atomicNumber();
    }

    /**
     * @brief returns the mass of the atom by index
     *
     * @param index
     * @return Mass
     */
    template <bool Const>
    Mass BasicMolView<Const>::getAtomMass(MolecularAtomIndex index) const
    {
        return _atoms[index.get()].get_mass();
    }

    /**
     * @brief returns the partial charge of the atom by index
     *
     * @param index
     * @return Charge
     */
    template <bool Const>
    Charge BasicMolView<Const>::getPartialCharge(MolecularAtomIndex index) const
    {
        return _atoms[index.get()].get_partialCharge();
    }

    /**
     * @brief returns the atom type of the atom by index
     *
     * @param index
     * @return AtomType
     */
    template <bool Const>
    AtomType BasicMolView<Const>::getAtomType(MolecularAtomIndex index) const
    {
        return _atoms[index.get()].get_atomType();
    }

    /**
     * @brief returns a view of the atom by index
     *
     * @param index
     * @return BasicAtomView<Const>
     */
    template <bool Const>
    BasicAtomView<Const> BasicMolView<Const>::getAtomView(
        MolecularAtomIndex index
    ) const
    {
        return BasicAtomView<Const>{_atoms[index.get()]};
    }

    /**
     * @brief returns a view of every atom of the molecule
     *
     * @return a range of BasicAtomView<Const>, one per atom in the order of
     * the molecule
     */
    template <bool Const>
    auto BasicMolView<Const>::getAtomViews() const
    {
        // a copy of the span: the range may outlive this view
        return std::span<AtomT>(_atoms) |
               pqviews::transform([](AtomT &atom)
                                  { return BasicAtomView<Const>{atom}; });
    }

    /**
     * @brief calculates the center of mass of the molecule
     *
     * @details distances are calculated relative to the first atom
     *
     * @param box
     */
    template <>
    inline void BasicMolView<false>::calculateCenterOfMass(const Box &box)
    {
        if (_atoms.empty())
            return;

        const auto com = calcCenter<CenterType::CenterOfMass>(
            _atoms,
            box,
            _atoms[0].get_position()
        );

        _molInfo->set_centerOfMass(com);
    }

    /**
     * @brief reconstructs atom positions around the current center-of-mass
     * image
     *
     * @details Molecules cut by the periodic box carry raw coordinate jumps
     * from the current box. Before a manostat changes the box, these jumps have
     * to be converted back to molecular internal vectors around the cached
     * molecular center of mass, otherwise the old box length leaks into
     * constrained intramolecular distances after the resize.
     *
     * @param box current simulation box
     */
    template <>
    inline void BasicMolView<false>::reconstructAtomsAroundCenterOfMass(
        const Box &box
    )
    {
        auto reconstructAtom = [&box, this](auto &atom)
        {
            auto position = atom.get_position();
            position -=
                box.calcShiftVector(position - _molInfo->get_centerOfMass());
            atom.set_position(position);
        };

        std::ranges::for_each(_atoms, reconstructAtom);
    }

    /**
     * @brief scales the positions of the molecule by shifting the center of
     * mass
     *
     * @details the scaling tensor has to be given in simulation space (see
     * scaleVelocity). The box is only used to apply the periodic boundary
     * conditions.
     *
     * @param scalingTensor scaling tensor in simulation space
     * @param box
     */
    template <>
    inline void BasicMolView<false>::scale(
        const QuantityTensor3D &scalingTensor,
        const Box              &box
    )
    {
        const auto &com   = _molInfo->get_centerOfMass();
        const auto  shift = scalingTensor * com - com;

        auto scaleAtomPosition = [&box, shift](auto &atom)
        {
            auto position  = atom.get_position();
            position      += shift;

            box.applyPBC(position);

            atom.set_position(position);
        };

        std::ranges::for_each(_atoms, scaleAtomPosition);
    }

    /**
     * @brief scales the center-of-mass velocity of the molecule
     *
     * @details pressure scaling moves molecules by their center of mass. The
     * matching velocity scaling must not change the internal molecular
     * velocities. The scaling tensor has to be given in simulation space:
     * - fixed angles: T * S * T^-1 (S is the scaling tensor in orthogonal
     *   space)
     * - orthorhombic box: S (T is the identity)
     * - full anisotropic: S
     *
     * @param scalingTensor scaling tensor in simulation space
     */
    template <>
    inline void BasicMolView<false>::scaleVelocity(
        const QuantityTensor3D &scalingTensor
    )
    {
        Momentum3D centerOfMassVelocity = Momentum::zero();

        for (const auto &atom : _atoms)
            centerOfMassVelocity += atom.get_mass() * atom.get_velocity();

        const auto comVelocity = centerOfMassVelocity / getMolMass();

        const auto scaledCenterOfMassVelocity = scalingTensor * comVelocity;

        const auto velocityShift = scaledCenterOfMassVelocity - comVelocity;

        auto shiftAtomVelocity = [velocityShift](auto &atom)
        { atom.add_velocity(velocityShift); };

        std::ranges::for_each(_atoms, shiftAtomVelocity);
    }

    /**
     * @brief returns the external global vdw types of the atoms in the molecule
     *
     * @return std::vector<ExtVdwType>
     */
    template <bool Const>
    std::vector<ExtVdwType> BasicMolView<Const>::getExternalGlobalVDWTypes(
    ) const
    {
        std::vector<ExtVdwType> externalGlobalVDWTypes;

        externalGlobalVDWTypes.reserve(_molInfo->get_numberOfAtoms());
        for (const auto &atom : _atoms)
            externalGlobalVDWTypes.push_back(atom.get_externalGlobalVDWType());

        return externalGlobalVDWTypes;
    }

    /**
     * @brief returns the atom masses of the atoms in the molecule
     *
     * @return std::vector<Mass>
     */
    template <bool Const>
    std::vector<Mass> BasicMolView<Const>::getAtomMasses() const
    {
        std::vector<Mass> atomMasses;

        atomMasses.reserve(_molInfo->get_numberOfAtoms());

        for (const auto &atom : _atoms) atomMasses.push_back(atom.get_mass());

        return atomMasses;
    }

    /**
     * @brief returns the partial charges of the atoms in the molecule
     *
     * @return std::vector<Charge>
     */
    template <bool Const>
    std::vector<Charge> BasicMolView<Const>::getPartialCharges() const
    {
        std::vector<Charge> partialCharges;
        partialCharges.reserve(_molInfo->get_numberOfAtoms());

        for (const auto &atom : _atoms)
            partialCharges.push_back(atom.get_partialCharge());

        return partialCharges;
    }

    /**
     * @brief sets the partial charges of the atoms in the molecule
     *
     * @param partialCharges
     */
    template <>
    inline void BasicMolView<false>::setPartialCharges(
        const std::vector<Charge> &partialCharges
    )
    {
        for (size_t i = 0; i < _molInfo->get_numberOfAtoms(); ++i)
            _atoms[i].set_partialCharge(partialCharges[i]);
    }

    /**
     * @brief sets the forces of the atoms in the molecule to zero
     *
     */
    template <>
    inline void BasicMolView<false>::setAtomForcesToZero()
    {
        std::ranges::for_each(
            _atoms,
            [](auto &atom) { atom.set_force(Force3D::zero()); }
        );
    }

    /**
     * @brief activates the molecule and it's atoms for hybrid calculations
     *
     */
    template <>
    inline void BasicMolView<false>::activateMolecule()
    {
        _molInfo->set_isActive(true);
        for (auto &atom : _atoms) atom.set_isActive(true);
    }

    /**
     * @brief deactivates the molecule and it's atoms for hybrid calculations
     *
     */
    template <>
    inline void BasicMolView<false>::deactivateMolecule()
    {
        _molInfo->set_isActive(false);
        for (auto &atom : _atoms) atom.set_isActive(false);
    }

    /**
     * @brief add a linalg::Vec3D to the current position of the atom by index
     *
     * @param index
     * @param position
     */
    template <>
    inline void BasicMolView<false>::addAtomPosition(
        MolecularAtomIndex index,
        const Pos3D       &position
    )
    {
        _atoms[index.get()].add_position(position);
    }

    /**
     * @brief  add a linalg::Vec3D to the current velocity of the atom by index
     *
     * @param index
     * @param velocity
     */
    template <>
    inline void BasicMolView<false>::addAtomVelocity(
        MolecularAtomIndex index,
        const Vel3D       &velocity
    )
    {
        _atoms[index.get()].add_velocity(velocity);
    }

    /**
     * @brief add a Force3D to the current force of the atom by index
     *
     * @param index
     * @param force
     */
    template <>
    inline void BasicMolView<false>::addAtomForce(
        MolecularAtomIndex index,
        const Force3D     &force
    )
    {
        _atoms[index.get()].add_force(force);
    }

    /**
     * @brief add a ShiftForce3D to the current shift force of the atom by
     * index
     *
     * @param index
     * @param shiftForce
     */
    template <>
    inline void BasicMolView<false>::addAtomShiftForce(
        MolecularAtomIndex  index,
        const ShiftForce3D &shiftForce
    )
    {
        _atoms[index.get()].add_shiftForce(shiftForce);
    }

    /**
     * @brief set the position of the atom by index
     *
     * @param index
     * @param position
     */
    template <>
    inline void BasicMolView<false>::setAtomPosition(
        MolecularAtomIndex index,
        const Pos3D       &position
    )
    {
        _atoms[index.get()].set_position(position);
    }

    /**
     * @brief set the velocity of the atom by index
     *
     * @param index
     * @param velocity
     */
    template <>
    inline void BasicMolView<false>::setAtomVelocity(
        MolecularAtomIndex index,
        const Vel3D       &velocity
    )
    {
        _atoms[index.get()].set_velocity(velocity);
    }

    /**
     * @brief set the force of the atom by index
     *
     * @param index
     * @param force
     */
    template <>
    inline void BasicMolView<false>::setAtomForce(
        MolecularAtomIndex index,
        const Force3D     &force
    )
    {
        _atoms[index.get()].set_force(force);
    }

    /**
     * @brief set the ShiftForce3D of the atom by index
     *
     * @param index
     * @param shiftForce
     */
    template <>
    inline void BasicMolView<false>::setAtomShiftForce(
        MolecularAtomIndex  index,
        const ShiftForce3D &shiftForce
    )
    {
        _atoms[index.get()].set_shiftForce(shiftForce);
    }

}   // namespace molsys

#endif   // MOLSYS__MOL_VIEW_TPP
