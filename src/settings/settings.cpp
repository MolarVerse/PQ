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

#include "settings.hpp"

#include <cmath>
#include <format>

#include "constraintSettings.hpp"
#include "enums/jobtype.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "hybridSettings.hpp"
#include "resetKineticsSettings.hpp"
#include "timingsSettings.hpp"
#include "unit_types.hpp"

namespace
{
    /**
     * @brief validates the resolved thermostat and temperature ramp values
     *
     * @details requires Settings::finalize() to have been called, as the end
     * temperature and ramp parameters are resolved there.
     *
     * @throws exc::InputFileException if the values are inconsistent
     */
    void validateThermostat(
        const ThermostatSettings& thermostatSettings,
        const KineticsSettings&   kinetics,
        const TimingsSettings&    timings,
        const GeneralSettings&    generalSettings
    )
    {
        const auto thermostatType = thermostatSettings.get_thermostatType();
        const auto hasRamp        = kinetics.is_startTemperatureSetByUser();

        if (isMDJobType(generalSettings.getJobtype()) &&
            (thermostatType == ThermostatType::BERENDSEN ||
             thermostatType == ThermostatType::VELOCITY_RESCALING))
        {
            if (timings.get_timeStep() >
                thermostatSettings.get_relaxationTime())
            {
                throw exc::InputFileException(
                    "The timestep must not exceed the thermostat relaxation "
                    "time"
                );
            }
        }

        if (thermostatType == ThermostatType::LANGEVIN)
        {
            auto maxTemperature = kinetics.get_endTemperature();

            if (hasRamp)
            {
                maxTemperature =
                    mstd::max(maxTemperature, kinetics.get_startTemperature());
            }

            const auto sigmaSquared = 4.0 * thermostatSettings.get_friction() *
                                      maxTemperature.quantity_from_zero() /
                                      timings.get_timeStep();

            if (!isfinite(sigmaSquared))
            {
                throw exc::InputFileException(
                    "Langevin thermostat parameters produce a non-finite "
                    "random-force scale"
                );
            }
        }

        if (thermostatType == ThermostatType::NOSE_HOOVER)
        {
            if (kinetics.get_endTemperature() <= Temperature::zero())
                throw exc::InputFileException(
                    "Nose-Hoover target temperature must be greater than zero"
                );

            if (hasRamp &&
                kinetics.get_startTemperature() <= Temperature::zero())
                throw exc::InputFileException(
                    "Nose-Hoover start temperature must be greater than zero"
                );
        }

        if (!hasRamp)
            return;

        const auto totalSteps = timings.get_numberOfSteps();
        const auto rampSteps  = kinetics.get_temperatureRampSteps();

        if (rampSteps > totalSteps)
        {
            throw exc::InputFileException(
                std::format(
                    "Number of total simulation steps {} is smaller than the "
                    "number of temperature ramping steps {}",
                    totalSteps,
                    rampSteps
                )
            );
        }

        const auto effectiveRampSteps = rampSteps == 0 ? totalSteps : rampSteps;
        const auto frequency          = kinetics.get_temperatureRampFrequency();

        if (frequency > effectiveRampSteps)
        {
            throw exc::InputFileException(
                std::format(
                    "Temperature ramp frequency {} is larger than the number "
                    "of ramping steps {}",
                    frequency,
                    effectiveRampSteps
                )
            );
        }
    }

    /**
     * @brief rejects the constraints that geometry optimizations do not apply
     *
     * @throws exc::InputFileException if mm-opt has M-SHAKE or distance
     * constraints active
     */
    void validateOptConstraints(
        const ConstraintSettings& constraintSettings,
        const GeneralSettings&    generalSettings
    )
    {
        const auto jobType = generalSettings.getJobtype();

        const auto unsupported =
            constraintSettings.isMShakeActivated() ||
            constraintSettings.isDistanceConstraintsActivated();

        if (!isOptJobType(jobType) || !unsupported)
        {
            return;
        }

        throw exc::InputFileException(
            std::format(
                "Job type {} does not apply M-SHAKE or distance constraints. "
                "Set shake = off or on and distance-constraints = off.",
                JobTypeMeta::toString(jobType)
            )
        );
    }
}   // namespace

/**
 * @brief Finalize the settings by finalizing each individual setting component
 */
void Settings::finalize()
{
    kinetics.finalize(timings.get_numberOfSteps());
    potentialSettings.finalize(generalSettings.getJobtype());
    resetKinetics.finalize(timings.get_numberOfSteps());
    manostatSettings.finalize(referenceSettings);
    outputFiles.finalize(
        generalSettings.getJobtype(),
        hessianSettings.get_optimizeBeforeHessian()
    );
    waterModelSettings.finalize(referenceSettings);
    constraintSettings.finalize(
        referenceSettings,
        waterModelSettings,
        generalSettings.getJobtype()
    );
    thermostatSettings.finalize(referenceSettings);
    hybridSettings.finalize(fileSettings, generalSettings.getJobtype());

    const auto& qmMethod = qmSettings.get_qmMethod();

    switch (qmMethod)
    {
        case QMMethod::ASE_DFTBPLUS:
            dftbSettings.finalize(referenceSettings);
            break;
        case QMMethod::ASE_XTB: xtbSettings.finalize(referenceSettings); break;
        case QMMethod::MACE:
        case QMMethod::DFTBPLUS:
        case QMMethod::FENNOL:
        case QMMethod::PYSCF:
        case QMMethod::TURBOMOLE:
        case QMMethod::ORCA:
        case QMMethod::NONE: break;
    }

    if (qmSettings.isExternalQMRunner())
        externalQMSettings.finalize();
}

/**
 * @brief Validate the finalized settings
 *
 * @details checks that depend on values resolved in finalize(), so this must
 * be called after finalize()
 */
void Settings::validate() const
{
    validateThermostat(thermostatSettings, kinetics, timings, generalSettings);
    validateOptConstraints(constraintSettings, generalSettings);
}
