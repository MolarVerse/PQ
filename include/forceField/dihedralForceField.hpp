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

#ifndef FORCE_FIELD__DIHEDRAL_FORCE_FIELD_HPP
#define FORCE_FIELD__DIHEDRAL_FORCE_FIELD_HPP

#include <vector>

#include "dihedral.hpp"
#include "enums/hybrid.hpp"
#include "strongTypes.hpp"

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
     * @class DihedralForceField
     *
     * @brief Represents a dihedral between four atoms.
     *
     */
    class DihedralForceField : public connectivity::Dihedral
    {
       private:
        DihedralId _type;
        bool       _isLinker = false;

        DihedralParams _params;

       public:
        DihedralForceField(
            const std::vector<molsys::Molecule *> &molecules,
            const std::vector<AtomIndex>          &atomIndices,
            DihedralId                             type
        );

        void calculateEnergyAndForces(
            const molsys::SimulationBox    &simulationBox,
            physicalData::PhysicalData     &physicalData,
            bool                            isImproperDihedral,
            const pot::CoulombPotential    &coulombPot,
            const pot::NonCoulombPotential &nonCoulombPot,
            SmoothingMethod                 smoothing,
            const PotentialSettings        &potentialSettings
        );

        /***************************
         * standard setter methods *
         ***************************/

        void setIsLinker(bool isLinker);
        void setParams(const DihedralParams &params);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] bool isLinker() const;

        [[nodiscard]] DihedralId            getType() const;
        [[nodiscard]] const DihedralParams &getParams() const;
    };

}   // namespace ff

#endif   // FORCE_FIELD__DIHEDRAL_FORCE_FIELD_HPP
