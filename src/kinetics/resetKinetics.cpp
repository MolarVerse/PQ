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

#include "resetKinetics.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string>

#include "exceptions.hpp"
#include "globalTimer.hpp"
#include "mathUtilities.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "staticMatrix.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

namespace
{
    using AngularVelocity3D =
        linalg::Vector3D<mstd::quantity<mstd::units::one / mstd::units::s>>;

    /**
     * @brief angular velocity of the rigid rotation with the given inertia
     * tensor and angular momentum
     *
     * @details Solves inertia * angularVelocity = angularMomentum. The
     * inverse of the inertia tensor is used as long as the tensor is well
     * conditioned. The tensor is singular for a linear system (no moment of
     * inertia around the axis) and zero for a single atom, where the plain
     * inverse is infinite: then the pseudo inverse of the symmetric tensor is
     * used. Directions without a moment of inertia cannot carry angular
     * momentum and are left out, they do not move any atom either.
     *
     * @param inertia inertia tensor around the center of mass
     * @param angularMomentum angular momentum around the center of mass
     * @return the angular velocity in 1/s
     */
    AngularVelocity3D angularVelocityOf(
        const InertiaTensor3D   &inertia,
        const AngularMomentum3D &angularMomentum
    )
    {
        // determinant relative to the cube of the trace of a well
        // conditioned tensor (a sphere has 1 / 27)
        constexpr double wellConditioned = 1e-6;
        // eigenvalues below this fraction of the largest one count as zero
        constexpr double relativeCutoff = 1e-12;

        const auto traceValue = linalg::trace(inertia);

        if (det(inertia) >
            wellConditioned * traceValue * traceValue * traceValue)
        {
            const auto omega = inverse(inertia) * angularMomentum;
            return AngularVelocity3D{omega[0], omega[1], omega[2]};
        }

        Eigen::Matrix3d inertiaValues;
        Eigen::Vector3d momentumValues;
        for (Eigen::Index row = 0; row < 3; ++row)
        {
            momentumValues[row] =
                angularMomentum[static_cast<size_t>(row)].numerical_value_in(
                    g_per_mol * angstrom * angstrom / s
                );
            for (Eigen::Index col = 0; col < 3; ++col)
            {
                inertiaValues(row, col) =
                    inertia[static_cast<size_t>(row)][static_cast<size_t>(col)]
                        .numerical_value_in(g_per_mol * angstrom * angstrom);
            }
        }

        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
            inertiaValues
        );
        const auto &moments = solver.eigenvalues();   // ascending
        const auto &axes    = solver.eigenvectors();

        Eigen::Vector3d omega = Eigen::Vector3d::Zero();
        for (Eigen::Index axis = 0; axis < 3; ++axis)
        {
            if (moments[axis] > relativeCutoff * moments[2])
            {
                omega += axes.col(axis) *
                         (axes.col(axis).dot(momentumValues) / moments[axis]);
            }
        }

        return AngularVelocity3D{omega[0] / s, omega[1] / s, omega[2] / s};
    }
}   // namespace

namespace kinetics
{
    /**
     * @brief Construct a new Reset Kinetics:: Reset Kinetics object
     *
     * @param settings The settings for resetting kinetics
     */
    ResetKinetics::ResetKinetics(const ResetKineticsSettings &settings)
        : _settings(settings)
    {
    }

    /**
     * @brief checks to reset angular momentum
     *
     * @param step The current simulation step
     * @param physicalData The physical data of the system
     * @param simulationBox The simulation box containing the system
     * @param targetTemperature The target temperature for the system
     */
    void ResetKinetics::reset(
        size_t                      step,
        physicalData::PhysicalData &physicalData,
        molsys::SimulationBox      &simulationBox,
        const Temperature          &targetTemperature
    ) const
    {
        auto _ = scopedTimer(TimerId::ResetKinetics, "Reset Kinetics");

        auto momentum        = physicalData.get_momentum();
        auto angularMomentum = physicalData.get_angularMomentum();
        auto temperature     = physicalData.get_temperature();

        auto resetTemp = (step <= _settings->get_nScale());
        resetTemp      = resetTemp || (0 == step % _settings->get_fScale());

        auto resetMom = (step <= _settings->get_nReset());
        resetMom      = resetMom || (0 == step % _settings->get_fReset());

        auto resetAngular = (step <= _settings->get_nResetAngular());
        resetAngular =
            resetAngular || (0 == step % _settings->get_fResetAngular());

        if (resetTemp)
        {
            resetTemperature(simulationBox, temperature, targetTemperature);
            momentum = simulationBox.calculateMomentum();
            resetMomentum(simulationBox, momentum);
            temperature     = simulationBox.calculateTemperature();
            momentum        = simulationBox.calculateMomentum();
            angularMomentum = simulationBox.calculateAngularMomentum(momentum);
        }
        else if (resetMom)
        {
            // temperature also needs reset of momentum, thus the else if
            ResetKinetics::resetMomentum(simulationBox, momentum);
            momentum        = simulationBox.calculateMomentum();
            temperature     = simulationBox.calculateTemperature();
            angularMomentum = simulationBox.calculateAngularMomentum(momentum);
        }

        if (resetAngular)
        {
            ResetKinetics::resetAngularMomentum(simulationBox, angularMomentum);
            temperature     = simulationBox.calculateTemperature();
            momentum        = simulationBox.calculateMomentum();
            angularMomentum = simulationBox.calculateAngularMomentum(momentum);
        }

        physicalData.set_temperature(temperature);
        physicalData.set_momentum(momentum);
        physicalData.set_angularMomentum(angularMomentum);
    }

    /**
     * @brief reset the temperature of the system - hard scaling
     *
     * @details calculate hard scaling factor for target temperature and current
     * temperature and scale all velocities
     *
     * @param simulationBox The simulation box containing the system
     * @param temperature The current temperature of the system
     * @param targetTemperature The target temperature to which the system
     * should be scaled
     *
     */
    void ResetKinetics::resetTemperature(
        molsys::SimulationBox &simulationBox,
        const Temperature     &temperature,
        const Temperature     &targetTemperature
    )
    {
        const auto targetTemp = targetTemperature;

        if (utilities::isZero(temperature))
        {
            throw exc::UserInputException(
                "Cannot rescale a zero-temperature system. Initialize "
                "velocities "
                "first."
            );
        }

        const auto lambda = mstd::sqrt(tempRatio(targetTemp, temperature));

        std::ranges::for_each(
            simulationBox.get_atoms(),
            [lambda](auto &atom) { atom->scaleVelocity(lambda); }
        );
    }

    /**
     * @brief reset the momentum of the system
     *
     * @details subtract momentum correction from all velocities - correction is
     * the total momentum divided by the total mass
     *
     * @param simulationBox The simulation box containing the system
     * @param momentum the current momentum of the system
     */
    void ResetKinetics::resetMomentum(
        molsys::SimulationBox &simulationBox,
        const Momentum3D      &momentum
    )
    {
        const auto momentumCorrection =
            momentum / simulationBox.get_totalMass();

        std::ranges::for_each(
            simulationBox.get_atoms(),
            [momentumCorrection](auto &atom)
            { atom->add_velocity(-momentumCorrection); }
        );
    }

    /**
     * @brief reset the angular momentum of the system
     *
     * @details subtract the velocity field of the rigid rotation with the
     * given angular momentum (angular velocity = inverse inertia tensor *
     * angular momentum, around the center of mass) from all velocities. The
     * inertia tensor may be singular (linear system, single atom), see
     * angularVelocityOf.
     *
     * @param simulationBox The simulation box containing the system
     * @param angularMomentum the current angular momentum of the system
     */
    void ResetKinetics::resetAngularMomentum(
        molsys::SimulationBox   &simulationBox,
        const AngularMomentum3D &angularMomentum
    )
    {
        simulationBox.calculateCenterOfMass();
        const auto centerOfMass = simulationBox.get_centerOfMass();

        InertiaTensor3D helperMatrix{Pos::zero() * Pos::zero() * Mass::zero()};

        auto addInertiaOfAtom = [&helperMatrix, &centerOfMass](const auto &atom)
        {
            auto       relativePosition = atom->get_position() - centerOfMass;
            const auto tensor =
                tensorProduct(relativePosition, relativePosition);
            helperMatrix += tensor * atom->get_mass();
        };

        std::ranges::for_each(simulationBox.get_atoms(), addInertiaOfAtom);

        const auto inertia =
            -helperMatrix + linalg::diagonalMatrix(linalg::trace(helperMatrix));
        const auto angularVelocity =
            angularVelocityOf(inertia, angularMomentum);

        auto correctVelocities = [&angularVelocity, &centerOfMass](auto &atom)
        {
            auto relativePosition = atom->get_position() - centerOfMass;
            atom->add_velocity(-cross(angularVelocity, relativePosition));
        };

        std::ranges::for_each(simulationBox.get_atoms(), correctVelocities);
    }

    /**
     * @brief reset the force of the system
     *
     * @details subtract force correction from all forces - correction is the
     * total force divided by the number of atoms
     *
     * @param step
     * @param simulationBox The simulation box containing the system
     */
    void ResetKinetics::resetForces(
        size_t                 step,
        molsys::SimulationBox &simulationBox
    ) const
    {
        if (0 != step % _settings->get_fResetForces())
            return;

        const auto forceVector = simulationBox.calculateTotalForceVector();
        const auto forceCorrection =
            forceVector / simulationBox.getNumberOfAtoms();

        std::ranges::for_each(
            simulationBox.get_atoms(),
            [forceCorrection](auto &atom) { atom->add_force(-forceCorrection); }
        );
    }

    /**
     * @brief warn once if the total momentum drifts above the threshold
     *
     * @details warns if the centre-of-mass velocity P/M exceeds
     * momentum_warn_threshold times the thermal velocity sqrt(kT/m) of the
     * mean atomic mass m = M/N, i.e. if P^2 > threshold^2 * N * M * kT
     *
     * @param step The current simulation step
     * @param physicalData The physical data before the kinetics reset
     * @param simulationBox The simulation box containing the system
     * @return the warning message, only for the first drift of a run
     */
    std::optional<std::string> ResetKinetics::checkMomentumDrift(
        size_t                            step,
        const physicalData::PhysicalData &physicalData,
        const molsys::SimulationBox      &simulationBox
    )
    {
        const auto threshold = _settings->get_momentumWarnThreshold();

        if (_momentumDriftWarned || threshold <= 0.0)
        {
            return std::nullopt;
        }

        const auto advice = _momentumDriftAdvice(step);

        if (!advice)
        {
            return std::nullopt;
        }

        const auto &momentum = physicalData.get_momentum();
        const auto  temperature =
            physicalData.get_temperature().quantity_from_zero();
        const auto nAtoms =
            static_cast<double>(simulationBox.getNumberOfAtoms());

        // momentum in amu*Angstrom/s, the velocity unit of TEMPERATURE_FACTOR
        const auto momentumSquared = normSquared(momentum);
        const auto thermalMomentumSquared =
            temperature * nAtoms * simulationBox.get_totalMass() * gas_constant;

        if (momentumSquared <= threshold * threshold * thermalMomentumSquared)
        {
            return std::nullopt;
        }

        _momentumDriftWarned = true;

        return std::format(
            "Total momentum reached {::N[.3f]} at step {}: the "
            "centre of mass moves faster than {} of the thermal velocity "
            "{}. Set momentum_warn_threshold = 0 to disable this warning.",
            norm(momentum),
            step,
            threshold,
            *advice
        );
    }

    /**
     * @brief explain why the momentum can drift with the current reset settings
     *
     * @param step The current simulation step
     * @return the advice, std::nullopt if the momentum is reset in this step
     */
    std::optional<std::string> ResetKinetics::_momentumDriftAdvice(
        size_t step
    ) const
    {
        const auto initialSteps = _settings->getInitialMomentumResetSteps();
        const auto interval     = _settings->getMomentumResetInterval();

        if (step <= initialSteps)
        {
            return std::nullopt;
        }

        if (interval)
        {
            if (*interval <= 1)
            {
                return std::nullopt;
            }

            return std::format(
                "between the momentum resets every {} steps (freset/fscale). "
                "Set a smaller freset to remove it more often",
                *interval
            );
        }

        if (initialSteps > 0)
        {
            return std::format(
                "and the momentum is only removed in the first {} steps "
                "(nreset/nscale). Set freset (e.g. freset = 100) to remove it "
                "periodically",
                initialSteps
            );
        }

        return "and no momentum reset is set. Set freset (e.g. freset = 100) "
               "to remove it periodically";
    }

}   // namespace kinetics
