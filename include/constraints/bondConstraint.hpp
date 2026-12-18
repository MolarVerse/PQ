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

#ifndef CONSTRAINTS__BOND_CONSTRAINT_HPP
#define CONSTRAINTS__BOND_CONSTRAINT_HPP

#include "bond.hpp"

namespace molsys
{
    class Molecule;        // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace constraints
{
    /**
     * @brief BondConstraint inherits from Bond
     *
     * @details it performs the shake and rattle algorithm on a bond constraint
     *
     */
    class BondConstraint : public connectivity::Bond
    {
       private:
        Distance    _targetBondLength;
        Pos3D       _shakeDistanceRef;
        Pos3D       _stepShakeRef     = Pos3D::zero();
        Mass        _shakeImpulse     = Mass::zero();
        Mass        _stepShakeImpulse = Mass::zero();
        MassPerTime _rattleImpulse    = MassPerTime::zero();

       public:
        BondConstraint(
            molsys::Molecule  *molecule1,
            molsys::Molecule  *molecule2,
            MolecularAtomIndex atomIndex1,
            MolecularAtomIndex atomIndex2,
            const Distance    &bondLength
        );

        void calculateConstraintBondRef(
            const molsys::SimulationBox &simulationBox
        );

        [[nodiscard]]
        DistanceSquared calculateDistanceDelta(
            const molsys::SimulationBox &
        ) const;
        [[nodiscard]] MassPerTime calculateVelocityDelta() const;

        [[nodiscard]]
        bool applyShake(
            const molsys::SimulationBox &,
            double,
            const Time &timeStep
        );

        [[nodiscard]] bool applyRattle(const MassPerTime &tolerance);

        /***************************
         * standard setter methods *
         ***************************/

        void setShakeDistanceRef(const Pos3D &shakeDistanceRef);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] const Distance &getTargetBondLength() const;
        [[nodiscard]] const Pos3D    &getShakeDistanceRef() const;
        [[nodiscard]] Momentum3D   getShakeMomentum(const Time &timeStep) const;
        [[nodiscard]] Momentum3D   getRattleMomentum() const;
        [[nodiscard]] const Pos3D &getStepShakeRef() const;
    };

}   // namespace constraints

#endif   // CONSTRAINTS__BOND_CONSTRAINT_HPP
