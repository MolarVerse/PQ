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

#include "bondConstraint.hpp"

#include <cmath>
#include <vector>

#include "distanceKernels.hpp"
#include "exceptions.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"

namespace constraints
{

    /**
     * @brief Constructor
     *
     * @param molecule1
     * @param molecule2
     * @param atomIndex1
     * @param atomIndex2
     * @param bondLength
     */
    BondConstraint::BondConstraint(
        molsys::Molecule  *molecule1,
        molsys::Molecule  *molecule2,
        MolecularAtomIndex atomIndex1,
        MolecularAtomIndex atomIndex2,
        const Distance    &bondLength
    )
        : connectivity::Bond(molecule1, molecule2, atomIndex1, atomIndex2),
          _targetBondLength(bondLength)
    {
    }

    /**
     * @brief calculates the reference bond data of a bond constraint
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     */
    void BondConstraint::calculateConstraintBondRef(
        const molsys::SimulationBox &simulationBox
    )
    {
        const auto dxyz = kernel::distVec(
            get_molecules()[0]->getAtomPosition(get_atomIndices()[0]),
            get_molecules()[1]->getAtomPosition(get_atomIndices()[1]),
            simulationBox
        );

        _stepShakeRef     = _shakeDistanceRef;
        _stepShakeImpulse = _shakeImpulse;
        _shakeImpulse     = Mass::zero();
        _rattleImpulse    = MassPerTime::zero();

        _shakeDistanceRef = dxyz;
    }

    /**
     * @brief calculates the distance delta of a bond constraint
     *
     * @param simulationBox
     *
     */
    DistanceSquared BondConstraint::calculateDistanceDelta(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto pos1 =
            get_molecules()[0]->getAtomPosition(get_atomIndices()[0]);
        const auto pos2 =
            get_molecules()[1]->getAtomPosition(get_atomIndices()[1]);

        auto dPosition = (pos1 - pos2);
        simulationBox.applyPBC(dPosition);

        const auto distanceSquared = normSquared(dPosition);
        const auto targetDistanceSquared =
            _targetBondLength * _targetBondLength;

        const auto delta = 0.5 * (targetDistanceSquared - distanceSquared);

        return delta;
    }

    /**
     * @brief applies the shake algorithm to a bond constraint
     *
     * @details if delta is not smaller than tolerance, the shake algorithm is
     * applied
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param tolerance
     * @param timeStep the integration time step used for velocity updates
     *
     * @return true if the bond constraint is satisfied within the tolerance,
     * false otherwise
     *
     * @throws exc::ShakeException if the reference bond vector is
     * degenerate (zero-length or non-finite), meaning the simulation has
     * become unstable
     */
    bool BondConstraint::applyShake(
        const molsys::SimulationBox &simulationBox,
        double                       tolerance,
        const Time                  &timeStep
    )
    {
        const auto delta = calculateDistanceDelta(simulationBox);

        if (mstd::fabs(delta / (_targetBondLength * _targetBondLength)) >
            tolerance)
        {
            auto *molecule1 = get_molecules()[0];
            auto *molecule2 = get_molecules()[1];

            const auto invMass1 =
                1 / molecule1->getAtomMass(get_atomIndices()[0]);
            const auto invMass2 =
                1 / molecule2->getAtomMass(get_atomIndices()[1]);

            const auto sumInvMass              = invMass1 + invMass2;
            const auto shakeDistanceRefSquared = normSquared(_shakeDistanceRef);

            if (!linalg::isFinite(_shakeDistanceRef) ||
                0.0 == shakeDistanceRefSquared)
            {
                throw exc::ShakeException(
                    "Degenerate shake reference bond vector - the reference "
                    "distance is zero-length or non-finite, the simulation "
                    "has become unstable"
                );
            }

            const auto shakeForce =
                delta / (sumInvMass) / shakeDistanceRefSquared;
            const auto dPosition = _shakeDistanceRef * shakeForce;

            molecule1->addAtomPosition(
                get_atomIndices()[0],
                +invMass1 * dPosition
            );
            molecule2->addAtomPosition(
                get_atomIndices()[1],
                -invMass2 * dPosition
            );

            const auto dVelocity = dPosition / timeStep;

            _shakeImpulse += shakeForce;

            molecule1->addAtomVelocity(
                get_atomIndices()[0],
                +invMass1 * dVelocity
            );
            molecule2->addAtomVelocity(
                get_atomIndices()[1],
                -invMass2 * dVelocity
            );

            return false;
        }

        return true;
    }

    /**
     * @brief calculates the velocity delta of a bond constraint
     *
     */
    MassPerTime BondConstraint::calculateVelocityDelta() const
    {
        const auto dVelocity =
            get_molecules()[0]->getAtomVelocity(get_atomIndices()[0]) -
            get_molecules()[1]->getAtomVelocity(get_atomIndices()[1]);

        const auto scalarProduct = dot(dVelocity, _shakeDistanceRef);

        const auto invMass1 =
            1 / get_molecules()[0]->getAtomMass(get_atomIndices()[0]);
        const auto invMass2 =
            1 / get_molecules()[1]->getAtomMass(get_atomIndices()[1]);

        const auto sumInvMass              = invMass1 + invMass2;
        const auto shakeDistanceRefSquared = normSquared(_shakeDistanceRef);

        const auto delta =
            -scalarProduct / (sumInvMass) / shakeDistanceRefSquared;

        return delta;
    }

    /**
     * @brief
     *
     * @details if delta is not smaller than tolerance, the rattle algorithm is
     * applied
     *
     */
    bool BondConstraint::applyRattle(const MassPerTime &tolerance)
    {
        const auto delta = calculateVelocityDelta();

        if (mstd::fabs(delta) > tolerance)
        {
            const auto dVelocity = delta * _shakeDistanceRef;

            _rattleImpulse += delta;

            const auto invMass1 =
                1 / get_molecules()[0]->getAtomMass(get_atomIndices()[0]);
            const auto invMass2 =
                1 / get_molecules()[1]->getAtomMass(get_atomIndices()[1]);

            get_molecules()[0]->addAtomVelocity(
                get_atomIndices()[0],
                +invMass1 * dVelocity
            );
            get_molecules()[1]->addAtomVelocity(
                get_atomIndices()[1],
                -invMass2 * dVelocity
            );

            return false;
        }

        return true;
    }

    /***************************
     * standard setter methods *
     ***************************/

    /**
     * @brief set the shake distance reference
     *
     * @param shakeDistanceRef
     */
    void BondConstraint::setShakeDistanceRef(const Pos3D &shakeDistanceRef)
    {
        _shakeDistanceRef = shakeDistanceRef;
    }

    /***************************
     * standard getter methods *
     ***************************/

    /**
     * @brief get the target bond length
     *
     * @return target bond length
     */
    [[nodiscard]]
    const Distance &BondConstraint::getTargetBondLength() const
    {
        return _targetBondLength;
    }

    /**
     * @brief get the shake distance reference
     *
     * @return shake distance reference
     */
    [[nodiscard]]
    const Pos3D &BondConstraint::getShakeDistanceRef() const
    {
        return _shakeDistanceRef;
    }

    /**
     * @brief momentum SHAKE gave the first atom in the last step, along the
     * reference bond of that step; the second atom got the opposite
     *
     * @param timeStep
     * @return Momentum3D
     */
    Momentum3D BondConstraint::getShakeMomentum(const Time &timeStep) const
    {
        return _stepShakeImpulse / timeStep * _stepShakeRef;
    }

    /**
     * @brief momentum RATTLE gave the first atom since the last reference
     * bond; the second atom got the opposite
     *
     * @return Momentum3D
     */
    Momentum3D BondConstraint::getRattleMomentum() const
    {
        return _rattleImpulse * _shakeDistanceRef;
    }

    /**
     * @brief the reference bond the last SHAKE acted along
     *
     * @return const Pos3D&
     */
    const Pos3D &BondConstraint::getStepShakeRef() const
    {
        return _stepShakeRef;
    }

}   // namespace constraints
