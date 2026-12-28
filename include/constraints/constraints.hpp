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

#ifndef CONSTRAINTS__CONSTRAINTS_HPP
#define CONSTRAINTS__CONSTRAINTS_HPP

#include <cstddef>
#include <mstd/types.hpp>
#include <vector>

#include "bondConstraint.hpp"
#include "distanceConstraint.hpp"
#include "enums/virial.hpp"
#include "mShakeReference.hpp"
#include "units/unit_types.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

class ConstraintSettings;   // forward declaration

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

/**
 * @brief namespace for all constraints
 */
namespace constraints
{
    class MShake;   // forward declaration

    /**
     * @class Constraints
     *
     * @brief class containing all constraints
     *
     * @details it performs the shake and rattle algorithm on all bond
     * constraints
     */
    class Constraints
    {
       private:
        mstd::ConstRef<ConstraintSettings> _constraintSettings;

        std::unique_ptr<MShake> _mShake;

        Time _startTime;

        std::vector<BondConstraint>     _bondConstraints;
        std::vector<DistanceConstraint> _distanceConstraints;

        linalg::StaticMatrix3x3<Action> _mShakeImpulseVirial =
            linalg::StaticMatrix3x3<Action>::zero();

       public:
        explicit Constraints(const ConstraintSettings &constraintSettings);
        Constraints(Constraints &&other) noexcept;
        Constraints &operator=(Constraints &&other) noexcept;
        Constraints(const Constraints &other) = delete;
        Constraints &operator=(const Constraints &other) = delete;
        ~Constraints();

        void calculateConstraintBondRefs(
            const molsys::SimulationBox &simulationBox
        );

        void initMShake();

        void applyShake(
            molsys::SimulationBox &simulationBox,
            const Time            &timeStep
        );
        void applyMShake(
            molsys::SimulationBox &simulationBox,
            const Time            &timeStep
        );
        void applyRattle(molsys::SimulationBox &simulationBox);
        void applyShakeToPositions(molsys::SimulationBox &simulationBox);
        void projectForces(molsys::SimulationBox &simulationBox);
        void applyDistanceConstraints(
            const molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const Time &time
        );
        void applyStaticDistanceConstraints(
            const molsys::SimulationBox &simulationBox,
            physicalData::PhysicalData  &physicalData
        );

        /************************
         * standard add methods *
         ************************/

        void addBondConstraint(const BondConstraint &bondConstraint);
        void addDistanceConstraint(const DistanceConstraint &distanceConst);
        void addMShakeReference(const MShakeReference &mShakeReference);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]]
        const std::vector<BondConstraint> &getBondConstraints() const;
        [[nodiscard]]
        const std::vector<DistanceConstraint> &getDistConstraints() const;
        [[nodiscard]]
        const std::vector<MShakeReference> &getMShakeReferences() const;

        [[nodiscard]] size_t getNumberOfBondConstraints() const;
        [[nodiscard]] size_t getNumberOfMShakeConstraints(
            molsys::SimulationBox &
        ) const;
        [[nodiscard]] size_t getNumberOfMShakeMolecules(
            molsys::SimulationBox &
        ) const;
        [[nodiscard]] size_t getNumberOfDistanceConstraints() const;

        /***************************
         * standard setter methods *
         ***************************/

        [[nodiscard]] VirialPerMol calculateVirial(
            const molsys::SimulationBox &simulationBox,
            VirialType                   virialType,
            const Time                  &timeStep
        ) const;

        void setStartTime(const Time &startTime);

       private:
        void _applyShake(
            molsys::SimulationBox &simulationBox,
            const Time            &timeStep
        );
        void _applyMShake(
            molsys::SimulationBox &simulationBox,
            const Time            &timeStep
        );

        void _applyRattle();
        void _applyMRattle(molsys::SimulationBox &simulationBox);

        void _addMShakeImpulseVirial(
            const molsys::SimulationBox &simulationBox,
            const std::vector<Vel3D>    &velocitiesBefore,
            bool                         useOldPositions
        );
        [[nodiscard]] std::vector<Vel3D> _mShakeVelocities(
            const molsys::SimulationBox &simulationBox
        ) const;
        void _applyDistanceConstraints(
            const molsys::SimulationBox &simulationBox,
            physicalData::PhysicalData  &physicalData,
            const Time                  &timeInterval
        );
    };

    inline void Constraints::setStartTime(const Time &startTime)
    {
        _startTime = startTime;
    }

}   // namespace constraints

#endif   // CONSTRAINTS__CONSTRAINTS_HPP
