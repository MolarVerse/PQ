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

#ifndef MOLSYS__ATOM_VIEW_TPP
#define MOLSYS__ATOM_VIEW_TPP

#include "atom.hpp"
#include "atomView.hpp"

namespace molsys
{
    /**
     * @brief Construct a new BasicAtomView object
     *
     * @tparam Const A boolean template parameter that determines whether the
     * view is const or non-const.
     * @param atom The atom to create a view for
     */
    template <bool Const>
    BasicAtomView<Const>::BasicAtomView(AtomT &atom) : _atom{&atom}
    {
    }

    /**
     * @brief returns whether the atom is active
     *
     * @return bool
     */
    template <bool Const>
    bool BasicAtomView<Const>::get_isActive() const
    {
        return _atom->get_isActive();
    }

    /**
     * @brief returns the name of the atom
     *
     * @return const std::string&
     */
    template <bool Const>
    const std::string &BasicAtomView<Const>::get_name() const
    {
        return _atom->get_name();
    }

    /**
     * @brief returns the atom type name of the atom
     *
     * @return const std::string&
     */
    template <bool Const>
    const std::string &BasicAtomView<Const>::get_atomTypeName() const
    {
        return _atom->get_atomTypeName();
    }

    /**
     * @brief returns the atomic number of the atom
     *
     * @return AtomNumber
     */
    template <bool Const>
    AtomNumber BasicAtomView<Const>::get_atomicNumber() const
    {
        return _atom->get_atomicNumber();
    }

    /**
     * @brief returns the mass of the atom
     *
     * @return Mass
     */
    template <bool Const>
    Mass BasicAtomView<Const>::get_mass() const
    {
        return _atom->get_mass();
    }

    /**
     * @brief returns the partial charge of the atom
     *
     * @return Charge
     */
    template <bool Const>
    Charge BasicAtomView<Const>::get_partialCharge() const
    {
        return _atom->get_partialCharge();
    }

    /**
     * @brief returns the QM charge of the atom, if it has one
     *
     * @return std::optional<Charge>
     */
    template <bool Const>
    std::optional<Charge> BasicAtomView<Const>::get_qmCharge() const
    {
        return _atom->get_qmCharge();
    }

    /**
     * @brief returns the atom type of the atom
     *
     * @return AtomType
     */
    template <bool Const>
    AtomType BasicAtomView<Const>::get_atomType() const
    {
        return _atom->get_atomType();
    }

    /**
     * @brief returns the external atom type of the atom
     *
     * @return ExtAtomType
     */
    template <bool Const>
    ExtAtomType BasicAtomView<Const>::get_externalAtomType() const
    {
        return _atom->get_externalAtomType();
    }

    /**
     * @brief returns the external global van der Waals type of the atom
     *
     * @return ExtVdwType
     */
    template <bool Const>
    ExtVdwType BasicAtomView<Const>::get_externalGlobalVDWType() const
    {
        return _atom->get_externalGlobalVDWType();
    }

    /**
     * @brief returns the internal global van der Waals type of the atom
     *
     * @return VdwType
     */
    template <bool Const>
    VdwType BasicAtomView<Const>::get_internalGlobalVDWType() const
    {
        return _atom->get_internalGlobalVDWType();
    }

    /**
     * @brief returns the position of the atom
     *
     * @return const Pos3D&
     */
    template <bool Const>
    const Pos3D &BasicAtomView<Const>::get_position() const
    {
        return _atom->get_position();
    }

    /**
     * @brief returns the old position of the atom
     *
     * @return const Pos3D&
     */
    template <bool Const>
    const Pos3D &BasicAtomView<Const>::get_positionOld() const
    {
        return _atom->get_positionOld();
    }

    /**
     * @brief returns the velocity of the atom
     *
     * @return const Vel3D&
     */
    template <bool Const>
    const Vel3D &BasicAtomView<Const>::get_velocity() const
    {
        return _atom->get_velocity();
    }

    /**
     * @brief returns the old velocity of the atom
     *
     * @return const Vel3D&
     */
    template <bool Const>
    const Vel3D &BasicAtomView<Const>::get_velocityOld() const
    {
        return _atom->get_velocityOld();
    }

    /**
     * @brief returns the force on the atom
     *
     * @return const Force3D&
     */
    template <bool Const>
    const Force3D &BasicAtomView<Const>::get_force() const
    {
        return _atom->get_force();
    }

    /**
     * @brief returns the old force on the atom
     *
     * @return const Force3D&
     */
    template <bool Const>
    const Force3D &BasicAtomView<Const>::get_forceOld() const
    {
        return _atom->get_forceOld();
    }

    /**
     * @brief returns the inner force on the atom
     *
     * @return const Force3D&
     */
    template <bool Const>
    const Force3D &BasicAtomView<Const>::get_forceInner() const
    {
        return _atom->get_forceInner();
    }

    /**
     * @brief returns the outer force on the atom
     *
     * @return const Force3D&
     */
    template <bool Const>
    const Force3D &BasicAtomView<Const>::get_forceOuter() const
    {
        return _atom->get_forceOuter();
    }

    /**
     * @brief returns the shift force of the atom
     *
     * @return const ShiftForce3D&
     */
    template <bool Const>
    const ShiftForce3D &BasicAtomView<Const>::get_shiftForce() const
    {
        return _atom->get_shiftForce();
    }

    /**
     * @brief set the mass of the atom from its name
     */
    template <>
    inline void BasicAtomView<false>::initMass()
    {
        _atom->initMass();
    }

    /**
     * @brief store the position of the atom as its old position
     */
    template <>
    inline void BasicAtomView<false>::updateOldPosition()
    {
        _atom->updateOldPosition();
    }

    /**
     * @brief store the velocity of the atom as its old velocity
     */
    template <>
    inline void BasicAtomView<false>::updateOldVelocity()
    {
        _atom->updateOldVelocity();
    }

    /**
     * @brief store the force on the atom as its old force
     */
    template <>
    inline void BasicAtomView<false>::updateOldForce()
    {
        _atom->updateOldForce();
    }

    /**
     * @brief scale the velocity of the atom by a factor
     *
     * @param scaleFactor
     */
    template <>
    inline void BasicAtomView<false>::scaleVelocity(double scaleFactor)
    {
        _atom->scaleVelocity(scaleFactor);
    }

    /**
     * @brief scale the velocity of the atom by one factor per component
     *
     * @param scaleFactor
     */
    template <>
    inline void BasicAtomView<false>::scaleVelocity(
        const linalg::Vec3D &scaleFactor
    )
    {
        _atom->scaleVelocity(scaleFactor);
    }

    /**
     * @brief scale the force on the atom by a factor
     *
     * @param scaleFactor
     */
    template <>
    inline void BasicAtomView<false>::scaleForce(double scaleFactor)
    {
        _atom->scaleForce(scaleFactor);
    }

    /**
     * @brief scale the force on the atom by one factor per component
     *
     * @param scaleFactor
     */
    template <>
    inline void BasicAtomView<false>::scaleForce(
        const linalg::Vec3D &scaleFactor
    )
    {
        _atom->scaleForce(scaleFactor);
    }

    /**
     * @brief remove the QM charge of the atom
     */
    template <>
    inline void BasicAtomView<false>::resetQMCharge()
    {
        _atom->resetQMCharge();
    }

    /**
     * @brief add a Pos3D to the position of the atom
     *
     * @param position
     */
    template <>
    inline void BasicAtomView<false>::add_position(const Pos3D &position)
    {
        _atom->add_position(position);
    }

    /**
     * @brief add a Vel3D to the velocity of the atom
     *
     * @param velocity
     */
    template <>
    inline void BasicAtomView<false>::add_velocity(const Vel3D &velocity)
    {
        _atom->add_velocity(velocity);
    }

    /**
     * @brief add a Force3D to the force on the atom
     *
     * @param force
     */
    template <>
    inline void BasicAtomView<false>::add_force(const Force3D &force)
    {
        _atom->add_force(force);
    }

    /**
     * @brief add a Force3D to the inner force on the atom
     *
     * @param forceInner
     */
    template <>
    inline void BasicAtomView<false>::add_forceInner(const Force3D &forceInner)
    {
        _atom->add_forceInner(forceInner);
    }

    /**
     * @brief add a Force3D to the outer force on the atom
     *
     * @param forceOuter
     */
    template <>
    inline void BasicAtomView<false>::add_forceOuter(const Force3D &forceOuter)
    {
        _atom->add_forceOuter(forceOuter);
    }

    /**
     * @brief add a ShiftForce3D to the shift force of the atom
     *
     * @param shiftForce
     */
    template <>
    inline void BasicAtomView<false>::add_shiftForce(
        const ShiftForce3D &shiftForce
    )
    {
        _atom->add_shiftForce(shiftForce);
    }

    /**
     * @brief set whether the atom is active
     *
     * @param isActive
     */
    template <>
    inline void BasicAtomView<false>::set_isActive(bool isActive)
    {
        _atom->set_isActive(isActive);
    }

    /**
     * @brief set the name of the atom
     *
     * @param name
     */
    template <>
    inline void BasicAtomView<false>::set_name(const std::string &name)
    {
        _atom->set_name(name);
    }

    /**
     * @brief set the atom type name of the atom
     *
     * @param atomTypeName
     */
    template <>
    inline void BasicAtomView<false>::set_atomTypeName(
        const std::string &atomTypeName
    )
    {
        _atom->set_atomTypeName(atomTypeName);
    }

    /**
     * @brief set the atomic number of the atom
     *
     * @param atomicNumber
     */
    template <>
    inline void BasicAtomView<false>::set_atomicNumber(AtomNumber atomicNumber)
    {
        _atom->set_atomicNumber(atomicNumber);
    }

    /**
     * @brief set the mass of the atom
     *
     * @param mass
     */
    template <>
    inline void BasicAtomView<false>::set_mass(Mass mass)
    {
        _atom->set_mass(mass);
    }

    /**
     * @brief set the partial charge of the atom
     *
     * @param partialCharge
     */
    template <>
    inline void BasicAtomView<false>::set_partialCharge(Charge partialCharge)
    {
        _atom->set_partialCharge(partialCharge);
    }

    /**
     * @brief set the QM charge of the atom
     *
     * @param qmCharge
     */
    template <>
    inline void BasicAtomView<false>::set_qmCharge(
        std::optional<Charge> qmCharge
    )
    {
        _atom->set_qmCharge(qmCharge);
    }

    /**
     * @brief set the atom type of the atom
     *
     * @param atomType
     */
    template <>
    inline void BasicAtomView<false>::set_atomType(AtomType atomType)
    {
        _atom->set_atomType(atomType);
    }

    /**
     * @brief set the external atom type of the atom
     *
     * @param externalAtomType
     */
    template <>
    inline void BasicAtomView<false>::set_externalAtomType(
        ExtAtomType externalAtomType
    )
    {
        _atom->set_externalAtomType(externalAtomType);
    }

    /**
     * @brief set the external global van der Waals type of the atom
     *
     * @param externalGlobalVDWType
     */
    template <>
    inline void BasicAtomView<false>::set_externalGlobalVDWType(
        ExtVdwType externalGlobalVDWType
    )
    {
        _atom->set_externalGlobalVDWType(externalGlobalVDWType);
    }

    /**
     * @brief set the internal global van der Waals type of the atom
     *
     * @param internalGlobalVDWType
     */
    template <>
    inline void BasicAtomView<false>::set_internalGlobalVDWType(
        VdwType internalGlobalVDWType
    )
    {
        _atom->set_internalGlobalVDWType(internalGlobalVDWType);
    }

    /**
     * @brief set the position of the atom
     *
     * @param position
     */
    template <>
    inline void BasicAtomView<false>::set_position(const Pos3D &position)
    {
        _atom->set_position(position);
    }

    /**
     * @brief set the old position of the atom
     *
     * @param positionOld
     */
    template <>
    inline void BasicAtomView<false>::set_positionOld(const Pos3D &positionOld)
    {
        _atom->set_positionOld(positionOld);
    }

    /**
     * @brief set the velocity of the atom
     *
     * @param velocity
     */
    template <>
    inline void BasicAtomView<false>::set_velocity(const Vel3D &velocity)
    {
        _atom->set_velocity(velocity);
    }

    /**
     * @brief set the old velocity of the atom
     *
     * @param velocityOld
     */
    template <>
    inline void BasicAtomView<false>::set_velocityOld(const Vel3D &velocityOld)
    {
        _atom->set_velocityOld(velocityOld);
    }

    /**
     * @brief set the force on the atom
     *
     * @param force
     */
    template <>
    inline void BasicAtomView<false>::set_force(const Force3D &force)
    {
        _atom->set_force(force);
    }

    /**
     * @brief set the old force on the atom
     *
     * @param forceOld
     */
    template <>
    inline void BasicAtomView<false>::set_forceOld(const Force3D &forceOld)
    {
        _atom->set_forceOld(forceOld);
    }

    /**
     * @brief set the inner force on the atom
     *
     * @param forceInner
     */
    template <>
    inline void BasicAtomView<false>::set_forceInner(const Force3D &forceInner)
    {
        _atom->set_forceInner(forceInner);
    }

    /**
     * @brief set the outer force on the atom
     *
     * @param forceOuter
     */
    template <>
    inline void BasicAtomView<false>::set_forceOuter(const Force3D &forceOuter)
    {
        _atom->set_forceOuter(forceOuter);
    }

    /**
     * @brief set the shift force of the atom
     *
     * @param shiftForce
     */
    template <>
    inline void BasicAtomView<false>::set_shiftForce(
        const ShiftForce3D &shiftForce
    )
    {
        _atom->set_shiftForce(shiftForce);
    }

}   // namespace molsys

#endif   // MOLSYS__ATOM_VIEW_TPP
