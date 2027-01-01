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

#include "dihedralForceField.hpp"

#include <cmath>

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
     * @brief Construct a new Dihedral Force Field:: Dihedral Force Field object
     *
     * @param molecules
     * @param atomIndices
     * @param type
     */
    DihedralForceField::DihedralForceField(
        const std::vector<molsys::MolView>    &molecules,
        const std::vector<MolecularAtomIndex> &atomIndices,
        DihedralId                             type
    )
        : Dihedral(molecules, atomIndices), _type(type)
    {
    }

    /**
     * @brief calculate energy and forces for a single dihedral
     *
     * @details if dihedral is a linker dihedral, correct coulomb and
     * non-coulomb energy and forces (only for non improper dihedrals)
     *
     * @param simulationBox the simulation simulationBox containing the system
     * @param physicalData the physical data of the system
     * @param isImproperDihedral true if the dihedral is improper, false
     * otherwise
     * @param coulombPot the coulomb potential of the system
     * @param nonCoulombPot the non-coulomb potential of the system
     * @param smoothing the smoothing method to use
     * @param potentialSettings the settings for the potential calculations
     */
    void DihedralForceField::calculateEnergyAndForces(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        bool                         isImproperDihedral,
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
        auto molecule4 = molecules[3];

        const auto &atomIndices = get_atomIndices();

        const auto position2 = molecule2.getAtomPosition(atomIndices[1]);
        const auto position3 = molecule3.getAtomPosition(atomIndices[2]);

        const auto position1 = molecule1.getAtomPosition(atomIndices[0]);
        const auto position4 = molecule4.getAtomPosition(atomIndices[3]);

        auto dPosition12 = (position1 - position2);
        auto dPosition23 = (position2 - position3);
        auto dPosition43 = (position4 - position3);

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition23);
        simulationBox.applyPBC(dPosition43);

        const auto crossPosition123 = cross(dPosition12, dPosition23);
        const auto crossPosition432 = cross(dPosition43, dPosition23);

        const auto distance123Squared = normSquared(crossPosition123);
        const auto distance432Squared = normSquared(crossPosition432);

        const auto distance23 = norm(dPosition23);

        auto phi = angle(crossPosition123, crossPosition432);
        phi      = dot(dPosition12, crossPosition432) > 0.0 ? -phi : phi;

        const auto cosine =
            mstd::cos((_params.frequency * phi) + _params.phaseShift);

        const auto energy = _params.forceConstant * (1.0 + cosine);

        if (isImproperDihedral)
            physicalData.addImproperEnergy(energy);
        else
            physicalData.addDihedralEnergy(energy);

        auto       factor           = distance23 / distance123Squared;
        const auto gradientVector12 = factor * crossPosition123;

        factor                      = distance23 / distance432Squared;
        const auto gradientVector43 = factor * crossPosition432;

        factor =
            dot(dPosition12, dPosition23) / (distance123Squared * distance23);
        const auto gradientVector123 = factor * crossPosition123;

        factor =
            dot(dPosition43, dPosition23) / (distance432Squared * distance23);
        const auto gradientVector432 = factor * crossPosition432;

        const auto diff123_432 = gradientVector123 - gradientVector432;

        // dφ/dr of the four atoms: the dihedral changes by rad per length
        const auto gradient0 = -gradientVector12 * rad;
        const auto gradient1 = (gradientVector12 + diff123_432) * rad;
        const auto gradient2 = (-gradientVector43 - diff123_432) * rad;
        const auto gradient3 = gradientVector43 * rad;

        // E = k (1 + cos(n φ + δ)), so -dE/dφ = k n sin(n φ + δ) per rad
        const auto sine =
            mstd::sin((_params.frequency * phi) + _params.phaseShift);
        const auto minusDEdPhi =
            (_params.forceConstant * _params.frequency * sine) / rad;

        // kcal/mol/rad × rad/Å = kcal/mol/Å
        molecule1.addAtomForce(atomIndices[0], minusDEdPhi * gradient0);
        molecule2.addAtomForce(atomIndices[1], minusDEdPhi * gradient1);
        molecule3.addAtomForce(atomIndices[2], minusDEdPhi * gradient2);
        molecule4.addAtomForce(atomIndices[3], minusDEdPhi * gradient3);

        if (_isLinker)
        {
            auto dPosition14 = (position1 - position4);
            simulationBox.applyPBC(dPosition14);

            const auto distance14Quantity = norm(dPosition14);

            if (distance14Quantity <
                potentialSettings.get_coulombRadiusCutoff())
            {
                const auto forceMagnitudeLinker =
                    correctLinker<DihedralForceField>(
                        coulombPot,
                        nonCoulombPot,
                        physicalData,
                        molecule1,
                        molecule4,
                        atomIndices[0],
                        atomIndices[3],
                        distance14Quantity,
                        potentialSettings.get_scale14Coulomb(),
                        potentialSettings.get_scale14VDW()
                    );

                const auto forcexyz =
                    forceMagnitudeLinker * (dPosition14 / distance14Quantity);

                using enum SmoothingMethod;

                Quantity smF = 0.0;

                if (smoothing == HOTSPOT &&
                    molecule1.get_molInfo()->get_hybridZone() ==
                        molsys::HybridZone::SMOOTHING)
                    smF = molecule1.get_molInfo()->getSmoothingFactor();

                if (!isImproperDihedral)
                    physicalData.addVirial(
                        tensorProduct(dPosition14, forcexyz) * (1 - smF)
                    );

                molecule1.addAtomForce(atomIndices[0], forcexyz);
                molecule4.addAtomForce(atomIndices[3], -forcexyz);
            }
        }
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief set if dihedral is a linker dihedral
     *
     * @param isLinker
     */
    void DihedralForceField::setIsLinker(bool isLinker)
    {
        _isLinker = isLinker;
    }

    /**
     * @brief set dihedral parameters
     *
     * @param params
     */
    void DihedralForceField::setParams(const DihedralParams &params)
    {
        _params = params;
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get if dihedral is a linker dihedral
     *
     * @return true
     * @return false
     */
    bool DihedralForceField::isLinker() const { return _isLinker; }

    /**
     * @brief get type of dihedral
     *
     * @return DihedralId
     */
    DihedralId DihedralForceField::getType() const { return _type; }

    /**
     * @brief get dihedral parameters

     * @return const DihedralParams&
     */
    const DihedralParams &DihedralForceField::getParams() const
    {
        return _params;
    }

}   // namespace ff
