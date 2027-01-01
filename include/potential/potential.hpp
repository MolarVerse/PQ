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

#ifndef POTENTIAL__POTENTIAL_HPP
#define POTENTIAL__POTENTIAL_HPP

#include <memory>
#include <mstd/types.hpp>
#include <utility>

#include "coulombPotential.hpp"
#include "nonCoulombPotential.hpp"
#include "units/unit_types.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace molsys
{
    class Box;             // forward declaration
    class Molecule;        // forward declaration
    class Atom;            // forward declaration
    class CellList;        // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

class WaterModelSettings;   // forward declaration
class HybridSettings;       // forward declaration

namespace pot
{
    struct QMChargeTag
    {
    };

    struct MMChargeTag
    {
    };

    /**
     * @class Potential
     *
     * @brief base class for all potential routines
     *
     * @details
     * possible options:
     * - brute force
     * - cell list
     *
     * @note _nonCoulPairsVec is just a container to store the
     * nonCoulombicPairs for later processing
     *
     */
    class Potential
    {
       private:
        mstd::ConstRef<HybridSettings>       _hybridSettings;
        std::shared_ptr<CoulombPotential>    _coulombPotential;
        std::shared_ptr<NonCoulombPotential> _nonCoulombPot;

       public:
        explicit Potential(const HybridSettings &hybridSettings);
        virtual ~Potential();

        virtual void calculateForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        ) = 0;

        void calculateQMMMForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        );

        virtual void calculateCoreToOuterForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        ) = 0;

        virtual void calculateLayerToOuterForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        ) = 0;

        virtual void calculateOuterToOuterForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        ) = 0;

        virtual void calculateHotspotSmoothingMMForces(
            molsys::SimulationBox &,
            physicalData::PhysicalData &,
            const molsys::CellList &,
            const WaterModelSettings &waterModelSettings,
            const PotentialSettings  &potentialSettings
        ) = 0;

        [[nodiscard]]
        virtual std::shared_ptr<Potential> clone() const = 0;

        template <typename ChargeTag1, typename ChargeTag2>
        [[nodiscard]]
        std::pair<EnergyPerMol, EnergyPerMol> calculateSingleInteraction(
            const molsys::Box            &box,
            molsys::Molecule             &mol1,
            molsys::Molecule             &mol2,
            molsys::Atom                 &atom1,
            molsys::Atom                 &atom2,
            const CoulombPotentialConfig &config
        ) const;

        template <typename ChargeTag1, typename ChargeTag2>
        [[nodiscard]]
        EnergyPerMol calculateSingleCoulombInteraction(
            const molsys::Box            &box,
            molsys::Atom                 &atom1,
            molsys::Atom                 &atom2,
            const CoulombPotentialConfig &config
        ) const;

        template <typename ChargeTag1, typename ChargeTag2>
        [[nodiscard]]
        std::pair<EnergyPerMol, EnergyPerMol> calculateSingleInteractionOneWay(
            const molsys::Box            &box,
            molsys::Molecule             &mol1,
            molsys::Molecule             &mol2,
            molsys::Atom                 &atom1,
            molsys::Atom                 &atom2,
            const CoulombPotentialConfig &config
        ) const;

        template <typename ChargeTag1, typename ChargeTag2>
        [[nodiscard]]
        EnergyPerMol calculateSingleCoulombInteractionOneWay(
            const molsys::Box            &box,
            molsys::Atom                 &atom1,
            molsys::Atom                 &atom2,
            const CoulombPotentialConfig &config
        ) const;

        template <typename T>
        void makeCoulombPotential(T potential);

        template <typename T>
        void makeNonCoulombPotential(const T &nonCoulombPot);

        template <typename T>
        [[nodiscard]]
        Charge getPartialCharge(molsys::Atom &atom) const;

        /***************************
         * standard setter methods *
         ***************************/

        void setNonCoulombPotential(
            const std::shared_ptr<NonCoulombPotential> &pot
        );

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] CoulombPotential    &getCoulombPotential() const;
        [[nodiscard]] NonCoulombPotential &getNonCoulombPotential() const;
        [[nodiscard]]
        std::shared_ptr<CoulombPotential> getCoulombPotSharedPtr() const;
        [[nodiscard]]
        std::shared_ptr<NonCoulombPotential> getNonCoulombPotSharedPtr() const;
    };

}   // namespace pot

#ifndef POTENTIAL__POTENTIAL_TPP
#include "potential.tpp"   // IWYU pragma: export
#endif

#endif   // POTENTIAL__POTENTIAL_HPP
