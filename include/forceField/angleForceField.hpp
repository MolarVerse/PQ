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

#ifndef FORCE_FIELD__ANGLE_FORCE_FIELD_HPP
#define FORCE_FIELD__ANGLE_FORCE_FIELD_HPP

#include <vector>

#include "angle.hpp"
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
     * @brief AngleForceField inherits from Angle
     *
     * @details force field object for a single angle, responsible for
     * calculating the energy and forces associated with the angle, including
     * corrections for linker angles if applicable.
     *
     */
    class AngleForceField : public connectivity::Angle
    {
       private:
        AngleId _type;
        bool    _isLinker = false;

        AngleParams _params;

       public:
        AngleForceField(
            const std::vector<molsys::Molecule *> &molecules,
            const std::vector<AtomIndex>          &atomIndices,
            AngleId                                type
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
        void setParams(const AngleParams &params);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] AngleId            getType() const;
        [[nodiscard]] bool               isLinker() const;
        [[nodiscard]] const AngleParams &getParams() const;
    };

}   // namespace ff

#endif   // FORCE_FIELD__ANGLE_FORCE_FIELD_HPP
