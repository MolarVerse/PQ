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

#ifndef FORCE_FIELD__BOND_FORCE_FIELD_HPP
#define FORCE_FIELD__BOND_FORCE_FIELD_HPP

#include "bond.hpp"
#include "enums/hybrid.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace molsys
{
    class Molecule;        // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace pot
{
    class CoulombPotential;      // forward declaration
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

class HybridSettings;      // forward declaration
class PotentialSettings;   // forward declaration

namespace ff
{
    /**
     * @brief BondForceField inherits from Bond
     *
     * @details force field object for single bond length
     *
     */
    class BondForceField : public connectivity::Bond
    {
       private:
        BondId _type;
        bool   _isLinker = false;

        BondParams _params;

       public:
        BondForceField(
            molsys::MolView    molecule1,
            molsys::MolView    molecule2,
            MolecularAtomIndex atomIndex1,
            MolecularAtomIndex atomIndex2,
            BondId             type
        );

        void calculateEnergyAndForces(
            const molsys::SimulationBox    &simulationBox,
            physicalData::PhysicalData     &physicalData,
            const pot::CoulombPotential    &coulombPot,
            const pot::NonCoulombPotential &nonCoulombPot,
            SmoothingMethod                 smoothing,
            const PotentialSettings        &potentialSettings
        );

        /***************************
         * standard setter methods *
         ***************************/

        void setIsLinker(bool isLinker);
        void setParams(const BondParams &params);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] BondId            getType() const;
        [[nodiscard]] bool              isLinker() const;
        [[nodiscard]] const BondParams &getParams() const;
    };

}   // namespace ff

#endif   // FORCE_FIELD__BOND_FORCE_FIELD_HPP
