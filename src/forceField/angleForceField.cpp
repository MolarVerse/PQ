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

#include "angleForceField.hpp"

#include <cmath>
#include <mstd/debugging.hpp>

#include "constants.hpp"
#include "coulombPotential.hpp"
#include "forceField.hpp"
#include "molecule.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace ff
{

    /**
     * @brief constructor
     *
     * @param molecules
     * @param atomIndices
     * @param type
     */
    AngleForceField::AngleForceField(
        const std::vector<molsys::MolView>    &molecules,
        const std::vector<MolecularAtomIndex> &atomIndices,
        AngleId                                type
    )
        : Angle(molecules, atomIndices), _type(type)
    {
    }

    /**
     * @brief calculate energy and forces for a single alpha
     *
     * @details if angle is a linker angle, correct coulomb and non-coulomb
     * energy and forces
     *
     * @param simulationBox the simulation simulationBox containing the system
     * @param physicalData the physical data of the system
     * @param coulombPot the coulomb potential of the system
     * @param nonCoulombPot the non-coulomb potential of the system
     * @param smoothing the smoothing method to use
     * @param potentialSettings the settings for the potential calculations
     */
    void AngleForceField::calculateEnergyAndForces(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        const pot::CoulombPotential &coulombPot,
        pot::NonCoulombPotential    &nonCoulombPot,
        SmoothingMethod              smoothing,
        const PotentialSettings     &potentialSettings
    )
    {
        const auto &molecules = get_molecules();

        if (molsys::allInactive(molecules))
            return;

        auto molecule1 = molecules[0];
        auto molecule2 = molecules[1];
        auto molecule3 = molecules[2];

        const auto &atomIndices = get_atomIndices();

        // central position of alpha
        const auto position1 = molecule1.getAtomPosition(atomIndices[0]);
        const auto position2 = molecule2.getAtomPosition(atomIndices[1]);
        const auto position3 = molecule3.getAtomPosition(atomIndices[2]);

        auto dPosition12 = position1 - position2;
        auto dPosition13 = position1 - position3;

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition13);

        const auto distance12Squared = normSquared(dPosition12);
        const auto distance13Squared = normSquared(dPosition13);

        const auto distance12 = mstd::sqrt(distance12Squared);
        const auto distance13 = mstd::sqrt(distance13Squared);

        const auto alpha            = angle(dPosition12, dPosition13);
        const auto equilibriumAngle = _params.equilibrium;
        const auto deltaAngle       = alpha - equilibriumAngle;

        auto forceMagnitude = -_params.forceConstant * deltaAngle;

        physicalData.addAngleEnergy(-forceMagnitude * deltaAngle / 2.0);

        auto forcexyz = Force3D::zero();

        // Guard against near-collinear angles where division by sin(alpha) is
        // unstable.
        const auto sinAlpha = mstd::sin(alpha);
        if (std::fabs(sinAlpha) >= COLINEAR_SINALPHA_THRESHOLD)
        {
            const auto normalDistance = distance12 * distance13 * sinAlpha;

            const auto normalPosition =
                cross(dPosition13, dPosition12) / normalDistance;

            // dα/dr for the two arm atoms: the angle changes by rad per length
            const auto gradient1 =
                (cross(dPosition12, normalPosition) / distance12Squared) * rad;
            const auto gradient2 =
                (cross(normalPosition, dPosition13) / distance13Squared) * rad;

            // forceMagnitude = -dE/dα in kcal/mol/rad, so this is kcal/mol/Å
            const auto force1 = forceMagnitude * gradient1;
            const auto force2 = forceMagnitude * gradient2;

            molecule2.addAtomForce(atomIndices[1], force1);
            molecule3.addAtomForce(atomIndices[2], force2);
            // vertex atom
            molecule1.addAtomForce(atomIndices[0], -(force1 + force2));
        }

        if (_isLinker)
        {
            auto dPosition23 = (position2 - position3);
            simulationBox.applyPBC(dPosition23);

            const auto distance23 = norm(dPosition23);

            if (distance23 < potentialSettings.get_coulombRadiusCutoff())
            {
                const auto forceMagnitudeLinker =
                    correctLinker<AngleForceField>(
                        coulombPot,
                        nonCoulombPot,
                        physicalData,
                        molecule2,
                        molecule3,
                        atomIndices[1],
                        atomIndices[2],
                        distance23,
                        potentialSettings.get_scale14Coulomb(),
                        potentialSettings.get_scale14VDW()
                    );

                forcexyz = forceMagnitudeLinker * dPosition23 / distance23;

                using enum SmoothingMethod;

                Quantity smF = 0.0;

                if (smoothing == HOTSPOT &&
                    molecule1.get_molInfo()->get_hybridZone() ==
                        molsys::HybridZone::SMOOTHING)
                    smF = molecule1.get_molInfo()->getSmoothingFactor();

                physicalData.addVirial(
                    tensorProduct(dPosition23, forcexyz) * (1 - smF)
                );

                molecule2.addAtomForce(atomIndices[1], forcexyz);
                molecule3.addAtomForce(atomIndices[2], -forcexyz);
            }
        }
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief set if angle is a linker angle
     *
     * @param isLinker
     */
    void AngleForceField::setIsLinker(bool isLinker) { _isLinker = isLinker; }

    /**
     * @brief set angle parameters
     *
     * @param params
     */
    void AngleForceField::setParams(const AngleParams &params)
    {
        _params = params;
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get if angle is a linker angle
     *
     * @return true
     * @return false
     */
    bool AngleForceField::isLinker() const { return _isLinker; }

    /**
     * @brief get type of angle
     *
     * @return AngleId
     */
    AngleId AngleForceField::getType() const { return _type; }

    /**
     * @brief get angle parameters
     *
     * @return const AngleParams&
     */
    const AngleParams &AngleForceField::getParams() const { return _params; }

}   // namespace ff
