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

#ifndef MOLSYS__ATOM_HPP
#define MOLSYS__ATOM_HPP

#include <mstd/utils.hpp>
#include <optional>
#include <string>

#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "vector3d.hpp"

namespace molsys
{

    class Box;   // forward declaration

    /**
     * @class Atom
     *
     * @brief containing all information about an atom
     */
    class Atom
    {
       private:
        std::string _name;
        std::string _atomTypeName;

        ExtVdwType _externalGlobalVDWType;
        VdwType    _internalGlobalVDWType;

        ExtAtomType _externalAtomType;
        AtomType    _atomType;

        bool _isActive = true;

        AtomNumber            _atomicNumber;
        Mass                  _mass          = Mass::zero();
        Charge                _partialCharge = Charge::zero();
        std::optional<Charge> _qmCharge      = std::nullopt;

        Pos3D _position    = Pos3D::zero();
        Pos3D _positionOld = Pos3D::zero();

        Vel3D _velocity    = Vel3D::zero();
        Vel3D _velocityOld = Vel3D::zero();

        Force3D      _force       = Force3D::zero();
        Force3D      _forceOld    = Force3D::zero();
        Force3D      _forceInner  = Force3D::zero();
        Force3D      _forceOuter  = Force3D::zero();
        VirialPerMol _shiftVirial = VirialPerMol::zero();

       public:
        Atom() = default;

        constexpr bool operator==(const Atom &other) const noexcept = default;

        void initMass();

        void updateOldPosition();
        void updateOldVelocity();
        void updateOldForce();

        void scaleVelocity(double scaleFactor);
        void scaleVelocity(const linalg::Vec3D &scaleFactor);
        void scaleForce(double scaleFactor);
        void scaleForce(const linalg::Vec3D &scaleFactor);

        void resetQMCharge();

        void addShiftVirial(const Pos3D &shift, const Force3D &force);

        ADDER(_position);
        ADDER(_velocity);
        ADDER(_force);
        ADDER(_forceInner);
        ADDER(_forceOuter);

        CONST_GETTER_SETTER(_isActive);

        CONST_GETTER_SETTER(_name);
        CONST_GETTER_SETTER(_atomTypeName);
        CONST_GETTER_SETTER(_atomicNumber);

        CONST_GETTER_SETTER(_mass);
        CONST_GETTER_SETTER(_partialCharge);
        CONST_GETTER_SETTER(_qmCharge);

        CONST_GETTER_SETTER(_atomType);
        CONST_GETTER_SETTER(_externalAtomType);
        CONST_GETTER_SETTER(_externalGlobalVDWType);
        CONST_GETTER_SETTER(_internalGlobalVDWType);

        CONST_GETTER_SETTER(_position);
        CONST_GETTER_SETTER(_positionOld);
        CONST_GETTER_SETTER(_velocity);
        CONST_GETTER_SETTER(_velocityOld);
        CONST_GETTER_SETTER(_force);
        CONST_GETTER_SETTER(_forceOld);
        CONST_GETTER_SETTER(_forceInner);
        CONST_GETTER_SETTER(_forceOuter);
        CONST_GETTER_SETTER(_shiftVirial);
    };

    /**
     * @brief add the virial of a pair force that acts across the periodic
     * boundary
     *
     * @details this is the tensor product of the shift vector and the force;
     * a box axis without a shift adds nothing
     *
     * @param shift shift vector of the pair (zero if both atoms are in the
     * same periodic image)
     * @param force force of the pair on this atom
     */
    inline void Atom::addShiftVirial(const Pos3D &shift, const Force3D &force)
    {
        for (size_t row = 0; row < 3; ++row)
        {
            if (shift[row] != Pos::zero())
            {
                _shiftVirial[row] += shift[row] * force;
            }
        }
    }

}   // namespace molsys

#endif   // MOLSYS__ATOM_HPP
