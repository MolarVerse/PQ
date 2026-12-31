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

#ifndef MOLSYS__ATOM_VIEW_HPP
#define MOLSYS__ATOM_VIEW_HPP

#include <optional>
#include <string>
#include <type_traits>

#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "vector3d.hpp"

namespace molsys
{
    class Atom;

    /**
     * @class BasicAtomView
     * @brief A handle to one atom with the accessors of Atom.
     *
     * @tparam Const A boolean template parameter that determines whether the
     * view is const or non-const.
     *
     * @details The view does not own the atom and is passed by value. Code
     * that works on one atom takes a view, so it does not depend on how the
     * simulation box stores the atom data.
     */
    template <bool Const>
    class BasicAtomView
    {
        using AtomT = std::conditional_t<Const, const Atom, Atom>;

        AtomT *_atom;

       public:
        explicit BasicAtomView(AtomT &atom);

        [[nodiscard]] bool                  get_isActive() const;
        [[nodiscard]] const std::string    &get_name() const;
        [[nodiscard]] const std::string    &get_atomTypeName() const;
        [[nodiscard]] AtomNumber            get_atomicNumber() const;
        [[nodiscard]] Mass                  get_mass() const;
        [[nodiscard]] Charge                get_partialCharge() const;
        [[nodiscard]] std::optional<Charge> get_qmCharge() const;
        [[nodiscard]] AtomType              get_atomType() const;
        [[nodiscard]] ExtAtomType           get_externalAtomType() const;
        [[nodiscard]] ExtVdwType            get_externalGlobalVDWType() const;
        [[nodiscard]] VdwType               get_internalGlobalVDWType() const;
        [[nodiscard]] const Pos3D          &get_position() const;
        [[nodiscard]] const Pos3D          &get_positionOld() const;
        [[nodiscard]] const Vel3D          &get_velocity() const;
        [[nodiscard]] const Vel3D          &get_velocityOld() const;
        [[nodiscard]] const Force3D        &get_force() const;
        [[nodiscard]] const Force3D        &get_forceOld() const;
        [[nodiscard]] const Force3D        &get_forceInner() const;
        [[nodiscard]] const Force3D        &get_forceOuter() const;
        [[nodiscard]] const ShiftForce3D   &get_shiftForce() const;

        void initMass();

        void updateOldPosition();
        void updateOldVelocity();
        void updateOldForce();

        void scaleVelocity(double scaleFactor);
        void scaleVelocity(const linalg::Vec3D &scaleFactor);
        void scaleForce(double scaleFactor);
        void scaleForce(const linalg::Vec3D &scaleFactor);

        void resetQMCharge();

        void add_position(const Pos3D &position);
        void add_velocity(const Vel3D &velocity);
        void add_force(const Force3D &force);
        void add_forceInner(const Force3D &forceInner);
        void add_forceOuter(const Force3D &forceOuter);
        void add_shiftForce(const ShiftForce3D &shiftForce);

        void set_isActive(bool isActive);
        void set_name(const std::string &name);
        void set_atomTypeName(const std::string &atomTypeName);
        void set_atomicNumber(AtomNumber atomicNumber);
        void set_mass(Mass mass);
        void set_partialCharge(Charge partialCharge);
        void set_qmCharge(std::optional<Charge> qmCharge);
        void set_atomType(AtomType atomType);
        void set_externalAtomType(ExtAtomType externalAtomType);
        void set_externalGlobalVDWType(ExtVdwType externalGlobalVDWType);
        void set_internalGlobalVDWType(VdwType internalGlobalVDWType);
        void set_position(const Pos3D &position);
        void set_positionOld(const Pos3D &positionOld);
        void set_velocity(const Vel3D &velocity);
        void set_velocityOld(const Vel3D &velocityOld);
        void set_force(const Force3D &force);
        void set_forceOld(const Force3D &forceOld);
        void set_forceInner(const Force3D &forceInner);
        void set_forceOuter(const Force3D &forceOuter);
        void set_shiftForce(const ShiftForce3D &shiftForce);
    };

    using AtomView      = BasicAtomView<false>;
    using ConstAtomView = BasicAtomView<true>;
}   // namespace molsys

#ifndef MOLSYS__ATOM_VIEW_TPP
#include "atomView.tpp"
#endif   // MOLSYS__ATOM_VIEW_TPP

#endif   // MOLSYS__ATOM_VIEW_HPP
