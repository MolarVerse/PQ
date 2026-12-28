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

#include "constraints.hpp"

#include <algorithm>
#include <format>
#include <vector>

#include "constraintSettings.hpp"
#include "exceptions.hpp"
#include "globalTimer.hpp"
#include "mShake.hpp"
#include "molecule.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace constraints
{
    /**
     * @brief constructor
     *
     **/
    Constraints::Constraints(const ConstraintSettings &constraintSettings)
        : _constraintSettings(constraintSettings),
          _mShake(std::make_unique<MShake>()),
          _startTime(0.0 * fs)
    {
    }

    Constraints::Constraints(Constraints &&other) noexcept            = default;
    Constraints &Constraints::operator=(Constraints &&other) noexcept = default;

    Constraints::~Constraints() = default;

    /**
     * @brief init M-Shake from M-Shake references
     *
     */
    void Constraints::initMShake() { _mShake->initMShake(); }

    /**
     * @brief calculates the reference bond data of all bond constraints
     *
     * @param simulationBox
     *
     */
    void Constraints::calculateConstraintBondRefs(
        const molsys::SimulationBox &simulationBox
    )
    {
        auto _ = scopedTimer(TimerId::Constraints, "Reference Bond Data");

        std::ranges::for_each(
            _bondConstraints,
            [&simulationBox](auto &bondConstraint)
            { bondConstraint.calculateConstraintBondRef(simulationBox); }
        );
    }

    /**
     * @brief applies both shake and mShake algorithm to all bond constraints
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param timeStep the integration time step used for velocity updates
     */
    void Constraints::applyShake(
        molsys::SimulationBox &simulationBox,
        const Time            &timeStep
    )
    {
        if (!_constraintSettings->isShakeLikeActive())
            return;

        _mShakeImpulseVirial = linalg::StaticMatrix3x3<Action>::zero();

        if (_constraintSettings->isShakeActivated())
            _applyShake(simulationBox, timeStep);

        if (_constraintSettings->isMShakeActivated())
            _applyMShake(simulationBox, timeStep);
    }

    /**
     * @brief applies the shake algorithm to all bond constraints
     *
     * @param simulationBox
     * @param timeStep the integration time step used for velocity updates
     *
     * @throws exc::ShakeException if shake algorithm does not
     * converge
     */
    void Constraints::_applyShake(
        molsys::SimulationBox &simulationBox,
        const Time            &timeStep
    )
    {
        auto _ = scopedTimer(TimerId::Constraints, "Shake");

        std::vector<bool> convergedVector;
        bool              converged = false;

        size_t iter = 0;

        while (!converged && iter <= _constraintSettings->get_shakeMaxIter())
        {
            convergedVector.clear();

            auto applyShakeSingleBond = [&simulationBox,
                                         &convergedVector,
                                         &timeStep,
                                         this](auto &bondConst)
            {
                convergedVector.push_back(bondConst.applyShake(
                    simulationBox,
                    _constraintSettings->get_shakeTolerance(),
                    timeStep
                ));
            };

            std::ranges::for_each(_bondConstraints, applyShakeSingleBond);

            converged = std::ranges::all_of(
                convergedVector,
                [](bool isConverged) { return isConverged; }
            );

            ++iter;
        }

        if (!converged)
        {
            throw exc::ShakeException(
                std::format(
                    "Shake algorithm did not converge for {} bonds.",
                    std::ranges::count(convergedVector, false)
                )
            );
        }
    }

    /**
     * @brief applies the mShake algorithm to all bond constraints
     *
     * @param simulationBox
     * @param timeStep the integration time step used for velocity updates
     *
     */
    void Constraints::_applyMShake(
        molsys::SimulationBox &simulationBox,
        const Time            &timeStep
    )
    {
        auto _ = scopedTimer(TimerId::Constraints, "MShake - Shake");

        const auto velocitiesBefore = _mShakeVelocities(simulationBox);

        _mShake->applyMShake(
            simulationBox,
            _constraintSettings->get_mshakeMaxIter(),
            _constraintSettings->get_mshakeTolerance(),
            timeStep
        );

        _addMShakeImpulseVirial(simulationBox, velocitiesBefore, true);
    }

    /**
     * @brief applies the rattle algorithm to all bond constraints
     *
     * @throws exc::ShakeException if rattle algorithm does not
     * converge
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     */
    void Constraints::applyRattle(molsys::SimulationBox &simulationBox)
    {
        if (!_constraintSettings->isShakeLikeActive())
            return;

        if (_constraintSettings->isShakeActivated())
            _applyRattle();

        if (_constraintSettings->isMShakeActivated())
            _applyMRattle(simulationBox);
    }

    /**
     * @brief applies the rattle algorithm to all bond constraints
     *
     * @throws exc::ShakeException if rattle algorithm does not
     * converge
     */
    void Constraints::_applyRattle()
    {
        auto _ = scopedTimer(TimerId::Constraints, "Rattle");

        std::vector<bool> convergedVector;
        bool              converged = false;

        size_t iter = 0;

        while (!converged && iter <= _constraintSettings->get_rattleMaxIter())
        {
            convergedVector.clear();

            auto applyRattleForSingleBond =
                [&convergedVector, this](auto &bondConstraint)
            {
                convergedVector.push_back(bondConstraint.applyRattle(
                    _constraintSettings->get_rattleTolerance()
                ));
            };

            std::ranges::for_each(_bondConstraints, applyRattleForSingleBond);

            converged = std::ranges::all_of(
                convergedVector,
                [](bool isConverged) { return isConverged; }
            );

            ++iter;
        }

        if (!converged)
        {
            throw exc::ShakeException(
                std::format(
                    "Rattle algorithm did not converge for {} bonds.",
                    std::ranges::count(convergedVector, false)
                )
            );
        }
    }

    /**
     * @brief corrects the positions with SHAKE or M-SHAKE, keeping the
     * velocities
     *
     * @details for geometry optimizations; the time step only enters the
     * velocity update of SHAKE, which is discarded
     *
     * @param simulationBox
     */
    void Constraints::applyShakeToPositions(
        molsys::SimulationBox &simulationBox
    )
    {
        if (!_constraintSettings->isShakeLikeActive())
        {
            return;
        }

        const auto velocities = simulationBox.flattenVelocities();

        applyShake(simulationBox, _constraintSettings->get_optRattleTimeStep());

        simulationBox.deFlattenVelocities(velocities);
    }

    /**
     * @brief removes the constraint components from the forces
     *
     * @details takes the bond references at the current positions and
     * applies RATTLE to the velocities M^-1 F dt with dt the
     * opt-rattle-timestep, so the forces become M P M^-1 F with P the RATTLE
     * projection. RATTLE stops at rattle-tolerance on these velocities, so a
     * larger dt projects the forces more tightly. The velocities are kept.
     *
     * @param simulationBox
     */
    void Constraints::projectForces(molsys::SimulationBox &simulationBox)
    {
        if (!_constraintSettings->isShakeLikeActive())
        {
            return;
        }

        calculateConstraintBondRefs(simulationBox);

        const auto  velocities = simulationBox.flattenVelocities();
        const auto &timeStep   = _constraintSettings->get_optRattleTimeStep();

        for (auto &atom : simulationBox.get_atoms())
        {
            atom.set_velocity(timeStep * atom.get_force() / atom.get_mass());
        }

        applyRattle(simulationBox);

        for (auto &atom : simulationBox.get_atoms())
        {
            atom.set_force(atom.get_mass() * atom.get_velocity() / timeStep);
        }

        simulationBox.deFlattenVelocities(velocities);
    }

    /**
     * @brief applies M-Shake Rattle algorithm
     *
     * @param simulationBox
     */
    void Constraints::_applyMRattle(molsys::SimulationBox &simulationBox)
    {
        auto _ = scopedTimer(TimerId::Constraints, "MShake - Rattle");

        const auto velocitiesBefore = _mShakeVelocities(simulationBox);

        _mShake->applyMRattle(simulationBox);

        _addMShakeImpulseVirial(simulationBox, velocitiesBefore, false);
    }

    /**
     * @brief the virial of the constraint forces of the last step
     *
     * @details call after RATTLE: SHAKE acted along the reference bond that
     * calculateConstraintBondRefs replaced, RATTLE along the new one, and each
     * bond only sums scalar impulses so the virial is built once here. With the
     * molecular virial only bonds between two molecules count, through their
     * centers of mass; M-SHAKE acts inside a molecule and only counts for the
     * atomic virial.
     *
     * @param simulationBox the simulation box for periodic boundary conditions
     * @param virialType atomic or molecular virial
     * @param timeStep the integration time step
     *
     * @return VirialPerMol
     */
    VirialPerMol Constraints::calculateVirial(
        const molsys::SimulationBox &simulationBox,
        VirialType                   virialType,
        const Time                  &timeStep
    ) const
    {
        if (virialType == VirialType::ATOMIC)
        {
            auto impulseVirial = _mShakeImpulseVirial;

            for (const auto &bondConstraint : _bondConstraints)
            {
                impulseVirial += tensorProduct(
                    bondConstraint.getStepShakeRef(),
                    bondConstraint.getShakeMomentum(timeStep)
                );
                impulseVirial += tensorProduct(
                    bondConstraint.getShakeDistanceRef(),
                    bondConstraint.getRattleMomentum()
                );
            }

            return impulseVirial / timeStep;
        }

        auto impulseVirial = linalg::StaticMatrix3x3<Action>::zero();

        for (const auto &bondConstraint : _bondConstraints)
        {
            const auto molecule1 = bondConstraint.get_molecules()[0];
            const auto molecule2 = bondConstraint.get_molecules()[1];

            if (molecule1.get_molInfo() == molecule2.get_molInfo())
                continue;

            auto centerOfMassDistance =
                molecule1.get_molInfo()->get_centerOfMass() -
                molecule2.get_molInfo()->get_centerOfMass();
            simulationBox.applyPBC(centerOfMassDistance);

            impulseVirial += tensorProduct(
                centerOfMassDistance,
                bondConstraint.getShakeMomentum(timeStep) +
                    bondConstraint.getRattleMomentum()
            );
        }

        return impulseVirial / timeStep;
    }

    /**
     * @brief adds the atomic impulse virial of M-SHAKE or M-RATTLE
     *
     * @details the impulse of each atom is its mass times its velocity
     * change; positions are taken relative to the first atom of the molecule
     *
     * @param simulationBox the simulation box
     * @param velocitiesBefore velocities of the M-SHAKE atoms before the
     * correction, in the order of _mShakeVelocities
     * @param useOldPositions true for M-SHAKE, which acts along the bonds of
     * the previous step
     */
    void Constraints::_addMShakeImpulseVirial(
        const molsys::SimulationBox &simulationBox,
        const std::vector<Vel3D>    &velocitiesBefore,
        bool                         useOldPositions
    )
    {
        size_t index = 0;

        for (const auto &molecule : simulationBox.getMolViews())
        {
            if (!_mShake->isMShakeType(molecule.get_molInfo()->get_moltype()))
            {
                continue;
            }

            const auto &atoms  = molecule.get_atoms();
            const auto  origin = useOldPositions ? atoms[0].get_positionOld()
                                                 : atoms[0].get_position();

            for (const auto &atom : atoms)
            {
                auto position  = useOldPositions ? atom.get_positionOld()
                                                 : atom.get_position();
                position      -= origin;
                simulationBox.applyPBC(position);

                const auto momentum =
                    atom.get_mass() *
                    (atom.get_velocity() - velocitiesBefore[index]);

                _mShakeImpulseVirial += tensorProduct(position, momentum);

                ++index;
            }
        }
    }

    /**
     * @brief velocities of all atoms in M-SHAKE molecules
     *
     * @param simulationBox the simulation box
     *
     * @return std::vector<Vel3D> in the order of molecules and their atoms
     */
    std::vector<Vel3D> Constraints::_mShakeVelocities(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        std::vector<Vel3D> velocities;

        for (const auto &molecule : simulationBox.getMolViews())
        {
            if (!_mShake->isMShakeType(molecule.get_molInfo()->get_moltype()))
            {
                continue;
            }

            for (const auto &atom : molecule.get_atoms())
            {
                velocities.push_back(atom.get_velocity());
            }
        }

        return velocities;
    }

    /**
     * @brief applies the distance constraints to all distance constraints
     *
     * @param simulationBox
     * @param physicalData the physical data object to update with constraint
     * energies
     * @param time
     *
     */
    void Constraints::applyDistanceConstraints(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        const Time                  &time
    )
    {
        if (!_constraintSettings->isDistanceConstraintsActivated())
            return;

        auto effective_time = time - _startTime;

        effective_time = effective_time > 0.0 * fs ? effective_time : -1 * fs;

        _applyDistanceConstraints(simulationBox, physicalData, effective_time);
    }

    /**
     * @brief applies the distance constraints with the time independent
     * spring constant
     *
     * @details for geometry optimizations, which have no simulation time
     *
     * @param simulationBox
     * @param physicalData the physical data object to update with constraint
     * energies
     */
    void Constraints::applyStaticDistanceConstraints(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData
    )
    {
        if (!_constraintSettings->isDistanceConstraintsActivated())
        {
            return;
        }

        _applyDistanceConstraints(simulationBox, physicalData, 0.0 * fs);
    }

    /**
     * @brief applies all distance constraints and stores their energies
     *
     * @param simulationBox
     * @param physicalData
     * @param timeInterval time since the start of the constraints, negative
     * to skip them
     */
    void Constraints::_applyDistanceConstraints(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData,
        const Time                  &timeInterval
    )
    {
        std::ranges::for_each(
            _distanceConstraints,
            [&simulationBox, timeInterval](auto &distanceConstraint)
            {
                distanceConstraint.applyDistanceConstraint(
                    simulationBox,
                    timeInterval
                );
            }
        );

        auto lowerEnergy = EnergyPerMol::zero();
        auto upperEnergy = EnergyPerMol::zero();

        std::ranges::for_each(
            _distanceConstraints,
            [&lowerEnergy](const auto &distanceConstraint)
            { lowerEnergy += distanceConstraint.get_lowerEnergy(); }
        );

        std::ranges::for_each(
            _distanceConstraints,
            [&upperEnergy](const auto &distanceConstraint)
            { upperEnergy += distanceConstraint.get_upperEnergy(); }
        );

        physicalData.set_lowerDistanceConstraints(lowerEnergy);
        physicalData.set_upperDistanceConstraints(upperEnergy);
    }

    /************************
     *                      *
     * standard add methods *
     *                      *
     ************************/

    /**
     * @brief adds a bond constraint to the constraints
     *
     * @param bondConstraint
     *
     */
    void Constraints::addBondConstraint(const BondConstraint &bondConstraint)
    {
        _bondConstraints.push_back(bondConstraint);
    }

    /**
     * @brief adds a distance constraint to the constraints
     *
     * @param distanceConstraint
     *
     */
    void Constraints::addDistanceConstraint(
        const DistanceConstraint &distanceConstraint
    )
    {
        _distanceConstraints.push_back(distanceConstraint);
    }

    /**
     * @brief adds a mShake reference to the constraints
     *
     * @param mShakeReference
     *
     */
    void Constraints::addMShakeReference(const MShakeReference &mShakeReference)
    {
        _mShake->addMShakeReference(mShakeReference);
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief returns all bond constraints
     *
     * @return all bond constraints
     */
    const std::vector<BondConstraint> &Constraints::getBondConstraints() const
    {
        return _bondConstraints;
    }

    /**
     * @brief returns all distance constraints
     *
     * @return all distance constraints
     */
    const std::vector<DistanceConstraint> &Constraints::getDistConstraints(
    ) const
    {
        return _distanceConstraints;
    }

    /**
     * @brief returns all mShake references
     *
     * @return all mShake references
     */
    const std::vector<MShakeReference> &Constraints::getMShakeReferences() const
    {
        return _mShake->getMShakeReferences();
    }

    /**
     * @brief returns the number of bond constraints
     *
     * @return the number of bond constraints
     */
    size_t Constraints::getNumberOfBondConstraints() const
    {
        return _bondConstraints.size();
    }

    /**
     * @brief returns the number of mShake constraints
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     *
     * @return the number of mShake constraints
     */
    size_t Constraints::getNumberOfMShakeConstraints(
        molsys::SimulationBox &simulationBox
    ) const
    {
        return _mShake->calcNumberOfBondConstraints(simulationBox);
    }

    /**
     * @brief returns the number of molecules constrained by M-Shake
     *
     * @param simulationBox
     * @return size_t
     */
    size_t Constraints::getNumberOfMShakeMolecules(
        molsys::SimulationBox &simulationBox
    ) const
    {
        return _mShake->calcNumberOfMShakeMolecules(simulationBox);
    }

    /**
     * @brief returns the number of distance constraints
     *
     * @return the number of distance constraints
     */
    size_t Constraints::getNumberOfDistanceConstraints() const
    {
        return _distanceConstraints.size();
    }

}   // namespace constraints
