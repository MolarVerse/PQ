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

#include "intraNonBondedMap.hpp"

#include "coulombPotential.hpp"
#include "nonCoulombPotential.hpp"
#include "physicalData.hpp"
#include "potentialSettings.hpp"
#include "simulationBox.hpp"

namespace intraNonBonded
{

    /**
     * @brief Construct a new Intra Non Bonded Map:: Intra Non Bonded Map object
     *
     * @param molecule
     * @param intraNonBondedType
     */
    IntraNonBondedMap::IntraNonBondedMap(
        molsys::Molecule        *molecule,
        IntraNonBondedContainer *intraNonBondedType
    )
        : _molecule(molecule), _intraNonBondedContainer(intraNonBondedType)
    {
    }

    /**
     * @brief calculate the intra non bonded interactions for a single
     * intraNonBondedMap (for a single molecule)
     *
     * @param coulombPotential
     * @param nonCoulombPotential
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     */
    void IntraNonBondedMap::calculate(
        const pot::CoulombPotential *coulombPotential,
        pot::NonCoulombPotential    *nonCoulombPotential,
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        const PotentialSettings     &potentialSettings
    ) const
    {
        auto        coulombEnergy    = EnergyPerMol::zero();
        auto        nonCoulombEnergy = EnergyPerMol::zero();
        const auto &box              = simulationBox.getBoxDimensions();

        const auto &partners = _intraNonBondedContainer->getPartners();

        for (MolecularAtomIndex atomIndex1{0};
             atomIndex1.get() < partners.size();
             ++atomIndex1)
        {
            for (const auto &partner : partners[atomIndex1.get()])
            {
                const auto [coulombEnergyTemp, nonCoulombEnergyTemp] =
                    calculateSingleInteraction(
                        atomIndex1,
                        partner,
                        box,
                        coulombPotential,
                        nonCoulombPotential,
                        potentialSettings
                    );

                coulombEnergy    += coulombEnergyTemp;
                nonCoulombEnergy += nonCoulombEnergyTemp;
            }
        }

        physicalData.addIntraCoulombEnergy(coulombEnergy);
        physicalData.addIntraNonCoulombEnergy(nonCoulombEnergy);
    }

    /**
     * @brief calculate the intra non bonded interactions for a single atomic
     * pair within a single molecule
     *
     * @param atomIdx1
     * @param partner partner atom and its 1-4 flag
     * @param box
     * @param coulPot
     * @param nonCoulPot
     * @param potentialSettings Reference to the PotentialSettings object used
     * to configure interaction cutoffs and other potential-related parameters
     *
     * @return std::pair<EnergyPerMol, EnergyPerMol> - the coulomb and
     * non-coulomb energy for the interaction
     */
    std::pair<EnergyPerMol, EnergyPerMol> IntraNonBondedMap::
        calculateSingleInteraction(
            MolecularAtomIndex           atomIdx1,
            const IntraNonBondedPartner &partner,
            const Pos3D                 &box,
            const pot::CoulombPotential *coulPot,
            pot::NonCoulombPotential    *nonCoulPot,
            const PotentialSettings     &potentialSettings
        ) const
    {
        if (!_molecule->get_isActive())
            return {EnergyPerMol::zero(), EnergyPerMol::zero()};

        auto coulombEnergy    = EnergyPerMol::zero();
        auto nonCoulombEnergy = EnergyPerMol::zero();

        const auto atomIdx2 = partner.atomIndex;
        const bool scale    = partner.isScaled14;

        const auto &pos1 = _molecule->getAtomPosition(atomIdx1);
        const auto &pos2 = _molecule->getAtomPosition(atomIdx2);

        auto       dPos = (pos1 - pos2);
        const auto txyz = -box * round(dPos / box);
        // TODO(97gamjak): https://github.com/MolarVerse/PQ/issues/911

        dPos                += txyz;
        const auto distance  = norm(dPos);

        if (distance < potentialSettings.get_coulombRadiusCutoff())
        {
            const auto charge1 = _molecule->getPartialCharge(atomIdx1);
            const auto charge2 = _molecule->getPartialCharge(atomIdx2);

            const auto chargeProduct = charge1 * charge2;

            auto [energy, force] = coulPot->calculate(distance, chargeProduct);

            if (scale)
            {
                const auto scaling  = potentialSettings.get_scale14Coulomb();
                energy             *= scaling;
                force              *= scaling;
            }
            coulombEnergy = energy;

            const auto atomType1 = _molecule->get_atomType(atomIdx1);
            const auto atomType2 = _molecule->get_atomType(atomIdx2);

            const auto globalVdwType1 =
                _molecule->get_internalGlobalVDWType(atomIdx1);
            const auto globalVdwType2 =
                _molecule->get_internalGlobalVDWType(atomIdx2);

            const auto moltype = _molecule->get_moltype();

            const std::tuple combinedIdx{
                moltype,
                moltype,
                atomType1,
                atomType2
            };

            const auto nonCoulombicPair = nonCoulPot->getNonCoulPair(
                combinedIdx,
                {globalVdwType1, globalVdwType2}
            );

            if (distance < nonCoulombicPair->get_radialCutoff())
            {
                auto [nonCoulombEnergyLocal, nonCoulombForce] =
                    nonCoulombicPair->calculate(distance);

                if (scale)
                {
                    const auto scaling     = potentialSettings.get_scale14VDW();
                    nonCoulombEnergyLocal *= scaling;
                    nonCoulombForce       *= scaling;
                }

                nonCoulombEnergy  = nonCoulombEnergyLocal;
                force            += nonCoulombForce;
            }

            const auto forcexyz = force * dPos / distance;

            const auto shiftForcexyz = forcexyz * txyz;

            _molecule->addAtomForce(atomIdx1, forcexyz);
            _molecule->addAtomForce(atomIdx2, -forcexyz);

            _molecule->addAtomShiftForce(atomIdx1, shiftForcexyz);
        }

        return {coulombEnergy, nonCoulombEnergy};
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get the IntraNonBondedContainer object
     *
     * @return IntraNonBondedContainer*
     */
    IntraNonBondedContainer *IntraNonBondedMap::getIntraNonBondedType() const
    {
        return _intraNonBondedContainer;
    }

    /**
     * @brief get the molecule pointer
     *
     * @return molsys::Molecule*
     */
    molsys::Molecule *IntraNonBondedMap::getMolecule() const
    {
        return _molecule;
    }

    /**
     * @brief get the partner atoms of the IntraNonBondedContainer object
     *
     * @return const std::vector<IntraNonBondedPartners>&
     */
    const std::vector<IntraNonBondedPartners> &IntraNonBondedMap::getPartners(
    ) const
    {
        return _intraNonBondedContainer->getPartners();
    }

}   // namespace intraNonBonded
