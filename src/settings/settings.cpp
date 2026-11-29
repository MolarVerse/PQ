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
        const auto thermostatType = thermostatSettings.getThermostatType();
        const auto hasRamp        = kinetics.isStartTemperatureSet();

        if (isMDJobType(generalSettings.getJobtype()) &&
            (thermostatType == ThermostatType::BERENDSEN ||
             thermostatType == ThermostatType::VELOCITY_RESCALING))
        {
            if (timings.getTimeStep() > thermostatSettings.getRelaxationTime())
            {
                throw exc::InputFileException(
                    "The timestep must not exceed the thermostat relaxation "
                    "time"
                );
            }
        }

        if (thermostatType == ThermostatType::LANGEVIN)
        {
            auto maxTemperature = kinetics.getEndTemperature();

            if (hasRamp)
            {
                maxTemperature =
                    mstd::max(maxTemperature, kinetics.getStartTemperature());
            }

            const auto sigmaSquared = 4.0 * thermostatSettings.getFriction() *
                                      maxTemperature.quantity_from_zero() /
                                      timings.getTimeStep();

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
            if (kinetics.getEndTemperature() <= Temperature::zero())
                throw exc::InputFileException(
                    "Nose-Hoover target temperature must be greater than zero"
                );

            if (hasRamp &&
                kinetics.getStartTemperature() <= Temperature::zero())
                throw exc::InputFileException(
                    "Nose-Hoover start temperature must be greater than zero"
                );
        }

        if (!hasRamp)
            return;

        const auto totalSteps = timings.getNumberOfSteps();
        const auto rampSteps  = kinetics.getRampingSteps();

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
        const auto frequency          = kinetics.getRampingFrequency();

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
     * @brief rejects constraints in geometry optimizations
     *
     * @details the optimizer does not apply them, so the run would silently
     * ignore them; a rigid water model turns SHAKE on in finalize()
     *
     * @throws exc::InputFileException if mm-opt has any constraint active
     */
    void validateOptConstraints(
        const ConstraintSettings& constraintSettings,
        const GeneralSettings&    generalSettings
    )
    {
        const auto jobType = generalSettings.getJobtype();

        if (!isOptJobType(jobType) || !constraintSettings.isActive())
        {
            return;
        }

        throw exc::InputFileException(
            std::format(
                "Job type {} does not apply SHAKE, M-SHAKE or distance "
                "constraints. Set shake = off and distance-constraints = off "
                "(a rigid water model also turns SHAKE on).",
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
    kinetics.finalize(timings.getNumberOfSteps());
    potentialSettings.finalize(generalSettings.getJobtype());
    resetKinetics.finalize(timings.getNumberOfSteps());
    manostatSettings.finalize(referenceSettings);
    outputFiles.finalize(
        generalSettings.getJobtype(),
        hessianSettings.get_optimizeBeforeHessian()
    );
    waterModelSettings.finalize(referenceSettings);
    constraintSettings.finalize(referenceSettings, waterModelSettings);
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
