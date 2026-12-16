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

#ifndef INTRA_NON_BONDED__INTRA_NON_BONDED_MAP_HPP
#define INTRA_NON_BONDED__INTRA_NON_BONDED_MAP_HPP

#include <utility>
#include <vector>

#include "intraNonBondedContainer.hpp"
#include "molecule.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace pot
{
    class CoulombPotential;      // forward declaration
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

class PotentialSettings;   // forward declaration

namespace intraNonBonded
{
    /**
     * @class IntraNonBondedMap
     *
     * @brief defines a map for a single molecule to its intra non bonded
     * interactions
     */
    class IntraNonBondedMap
    {
       private:
        molsys::Molecule        *_molecule;
        IntraNonBondedContainer *_intraNonBondedContainer;

       public:
        explicit IntraNonBondedMap(
            molsys::Molecule        *molecule,
            IntraNonBondedContainer *intraNonBondedType
        );

        void calculate(
            const pot::CoulombPotential    *coulombPotential,
            const pot::NonCoulombPotential &nonCoulombPotential,
            const molsys::SimulationBox    &simulationBox,
            physicalData::PhysicalData     &physicalData,
            const PotentialSettings        &potentialSettings
        ) const;

        [[nodiscard]]
        std::pair<EnergyPerMol, EnergyPerMol> calculateSingleInteraction(
            AtomIndex                       atomIdx1,
            const IntraNonBondedPartner    &partner,
            const Pos3D                    &box,
            const pot::CoulombPotential    *coulPot,
            const pot::NonCoulombPotential &nonCoulPot,
            const PotentialSettings        &potentialSettings
        ) const;

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] IntraNonBondedContainer *getIntraNonBondedType() const;
        [[nodiscard]] molsys::Molecule        *getMolecule() const;
        [[nodiscard]] const std::vector<IntraNonBondedPartners> &getPartners(
        ) const;
    };

}   // namespace intraNonBonded

#endif   // INTRA_NON_BONDED__INTRA_NON_BONDED_MAP_HPP
