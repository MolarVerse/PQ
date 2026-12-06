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

#ifndef CONSTRAINTS__M_SHAKE_HPP
#define CONSTRAINTS__M_SHAKE_HPP

#include <memory>
#include <vector>

#include "mShakeReference.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace constraints
{

    /**
     * @class MShake
     *
     * @brief class containing all information about the mShake algorithm
     *
     * @details it performs the mShake algorithm on all bond constraints
     */
    class MShake
    {
       private:
        std::vector<MShakeReference>              _mShakeReferences;
        std::vector<std::vector<DistanceSquared>> _mShakeRSquaredRefs;

        struct MShakeMatrices;
        std::unique_ptr<MShakeMatrices> _mShakeMatrices;

       public:
        MShake();
        ~MShake();

        void initMShake();
        void initMShakeReferences();
        void applyMShake(
            molsys::SimulationBox &simulationBox,
            size_t                 maxIter,
            double                 tolerance,
            const Time            &timeStep
        );
        void applyMRattle(molsys::SimulationBox &);

        [[nodiscard]]
        size_t calcNumberOfMShakeMolecules(molsys::SimulationBox &) const;
        [[nodiscard]]
        size_t calcNumberOfBondConstraints(molsys::SimulationBox &) const;

        [[nodiscard]] bool   isMShakeType(MolType molType) const;
        [[nodiscard]] size_t findMShakeReferenceIndex(MolType molType) const;
        [[nodiscard]]
        const MShakeReference &findMShakeRef(MolType molType) const;
        [[nodiscard]]
        const std::vector<MShakeReference> &getMShakeReferences() const;

        void addMShakeReference(const MShakeReference &mShakeReference);
    };
}   // namespace constraints

#endif   // CONSTRAINTS__M_SHAKE_HPP
