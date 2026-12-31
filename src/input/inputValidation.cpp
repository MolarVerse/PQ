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

#include <cmath>
#include <format>

#include "enums/jobType.hpp"
#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "generalSettings.hpp"
#include "hessianSettings.hpp"
#include "inputFileReader.hpp"
#include "manostatSettings.hpp"
#include "optimizerSettings.hpp"
#include "potentialSettings.hpp"
#include "qmSettings.hpp"
#include "settings.hpp"
#include "simulationBoxSettings.hpp"
#include "thermostatSettings.hpp"

namespace input
{

    namespace
    {
        /**
         * @brief validates settings used by active optimization jobs
         *
         * @throws exc::UserInputException if the learning-rate strategy or
         * bounds are invalid
         */
        void validateOptimizer(const Settings& settings)
        {
            const auto& jobType = settings.generalSettings.get_jobType();
            const auto  optimizerActive =
                isOptJobType(jobType) ||
                (jobType == JobType::MM_HESSIAN &&
                 settings.hessianSettings.get_optimizeBeforeHessian());

            if (!optimizerActive)
                return;

            settings.optimizerSettings.validateLearningRateStrategy();
            settings.optimizerSettings.validateLearningRateBounds();
        }
    }   // namespace

    /**
     * @brief validates semantic dependencies between parsed input keywords
     *
     * @details this is intended for cross-keyword checks that cannot be
     * verified within a single keyword parser.
     */
    void InputFileReader::validateInputConfiguration(
        const Settings& settings
    ) const
    {
        _validateRequiredKeywords(settings);
        _validateTimings(settings);
        validateOptimizer(settings);

        const auto& jobType = settings.generalSettings.get_jobType();
        if (isQMActivated(jobType))
        {
            _validateQM(
                settings.qmSettings,
                settings.maceSettings,
                settings.dftbSettings
            );
        }
        if (isHybridJobType(jobType))
        {
            _validateHybridQMMethod(settings.qmSettings.get_qmMethod());
        }
        _validateThermostat(
            settings.simulationBoxSettings,
            settings.thermostatSettings
        );
        _validateManostat(settings.manostatSettings, settings.timings, jobType);
        _validateCellList(
            settings.potentialSettings.get_coulombRadiusCutoff(),
            jobType,
            settings.generalSettings
        );
        _validateReactionFieldCoulomb(
            settings.potentialSettings.get_coulombLRType()
        );
        _validateRingPolymer(settings.generalSettings.get_jobType());
    }

    /**
     * @brief validates that the QM method can be used for QM/MM
     *
     * @details mirrors HybridSetup::validateQMMethod, so that the validation
     * modes of PQ reject what the start of the simulation rejects
     *
     * @param qmMethod
     *
     * @throws exc::InputFileException if the QM method does not support
     * hybrid type calculations
     */
    void InputFileReader::_validateHybridQMMethod(QMMethod qmMethod)
    {
        if (!supportsHybrid(qmMethod))
        {
            throw exc::InputFileException(
                std::format(
                    "QM method \"{}\" is not supported for hybrid type "
                    "calculations. Supported QM methods are \"dftbplus\", "
                    "\"turbomole\" and \"orca\".",
                    QMMethodMeta::toString(qmMethod)
                )
            );
        }
    }

    /**
     * @brief validates the keywords that every input file needs
     *
     * @throws exc::InputFileException if `jobType` or `start_file` is missing
     */
    void InputFileReader::_validateRequiredKeywords(const Settings& settings)
    {
        if (!settings.generalSettings.is_jobTypeSetByUser())
        {
            throw exc::InputFileException(
                "Missing keyword \"jobType\" in input file"
            );
        }

        if (!settings.fileSettings.is_startFileSetByUser())
        {
            throw exc::InputFileException(
                "Missing keyword \"start_file\" in input file"
            );
        }
    }

    /**
     * @brief validates conditionally required timing keywords
     *
     * @throws exc::UserInputException if `nstep` or `timestep` is missing for a
     * job type that requires it
     */
    void InputFileReader::_validateTimings(const Settings& settings) const
    {
        using enum JobType;

        const auto jobType = settings.generalSettings.get_jobType();
        const auto requiresNumberOfSteps =
            isMDJobType(jobType) || isOptJobType(jobType) ||
            (jobType == MM_HESSIAN &&
             settings.hessianSettings.get_optimizeBeforeHessian());

        if (requiresNumberOfSteps && !getKeywordSet("nstep"))
        {
            throw exc::UserInputException(
                std::format(
                    "Job type {} selected. Please set nstep in the input file.",
                    JobTypeMeta::toString(jobType)
                )
            );
        }

        if (isMDJobType(jobType) && !getKeywordSet("timestep"))
        {
            throw exc::UserInputException(
                std::format(
                    "Molecular Dynamics job type {} selected. Please set the "
                    "time step in the input file.",
                    JobTypeMeta::toString(jobType)
                )
            );
        }
    }

    /**
     * @brief validates QM keyword dependencies
     *
     * @throws exc::InputFileException if selected QM settings require missing
     * or incompatible keywords
     */
    void InputFileReader::_validateQM(
        const QMSettings&   qmSettings,
        const MaceSettings& maceSettings,
        const DftbSettings& dftbSettings
    ) const
    {
        if (!qmSettings.is_qmMethodSetByUser())
            throw exc::InputFileException(
                "QM job selected but the \"qm_prog\" keyword has not been set"
            );

        const auto qmMethod = qmSettings.get_qmMethod();

        if (qmMethod == QMMethod::ASE_DFTBPLUS)
        {
            if (dftbSettings.get_slakosType() == SlakosType::NONE)
                throw exc::InputFileException(
                    "ASE-DFTB+ requires slakos to be 3ob, matsci, or custom"
                );

            if (dftbSettings.get_slakosType() == SlakosType::CUSTOM &&
                !getKeywordSet("slakos_path"))
            {
                throw exc::InputFileException(
                    "Custom Slater-Koster parameters require the "
                    "\"slakos_path\" keyword"
                );
            }

            auto useThirdOrder = dftbSettings.get_useThirdOrderDftb();

            if (dftbSettings.get_slakosType() == SlakosType::THREEOB &&
                !getKeywordSet("third_order"))
                useThirdOrder = true;

            if (!useThirdOrder && getKeywordSet("hubbard_derivs"))
            {
                throw exc::InputFileException(
                    "You have set custom Hubbard derivatives but disabled 3rd "
                    "order DFTB. This setup is invalid."
                );
            }

            if (useThirdOrder &&
                dftbSettings.get_slakosType() != SlakosType::THREEOB &&
                !getKeywordSet("hubbard_derivs"))
            {
                throw exc::InputFileException(
                    "Third order DFTB requires the \"hubbard_derivs\" keyword "
                    "unless the 3ob slakos are used. This setup is invalid."
                );
            }
        }

        if (qmMethod == QMMethod::FENNOL && !getKeywordSet("fennol_model_path"))
        {
            throw exc::InputFileException(
                "The FeNNol QM runner has been selected but the "
                "\"fennol_model_path\" keyword has not been set. This setup is "
                "invalid."
            );
        }

        if (qmMethod != QMMethod::MACE)
            return;

        const auto modelType    = maceSettings.get_maceModelType();
        const auto model        = maceSettings.get_maceModel();
        const auto modelPathSet = getKeywordSet("mace_model_path");

        if (modelType != MaceModelType::MACE_MP && model != MaceModel::SMALL &&
            model != MaceModel::MEDIUM && model != MaceModel::LARGE)
        {
            throw exc::InputFileException(
                std::format(
                    "The '{}' model size is only compatible with the '{}' "
                    "model "
                    "type.",
                    MaceModelMeta::toString(model),
                    MaceModelTypeMeta::toString(MaceModelType::MACE_MP)
                )
            );
        }

        if (model == MaceModel::CUSTOM && !modelPathSet)
        {
            throw exc::InputFileException(
                "You have requested a custom MACE model but haven't provided a "
                "MACE model path."
                "This setup is invalid."
            );
        }

        if (model != MaceModel::CUSTOM && modelPathSet)
        {
            throw exc::InputFileException(
                "You have set a custom MACE model path without requesting a "
                "custom "
                "mace model size."
                "This setup is invalid."
            );
        }

        if (maceSettings.get_maceMode() != MaceMode::ULTRAFAST)
        {
            if (getKeywordSet("mace_neighbor_skin"))
            {
                throw exc::InputFileException(
                    "mace_neighbor_skin is only used with mace_mode = ultrafast"
                );
            }
            return;
        }

        if (qmSettings.get_useDispersionCorr())
        {
            throw exc::InputFileException(
                "mace_mode = ultrafast does not support dispersion = on"
            );
        }
    }

    /**
     * @brief validates thermostat keyword dependencies
     *
     * @details only checks which keywords were given. Checks on the resolved
     * values are done in Settings::validate() after Settings::finalize().
     *
     * @throws exc::InputFileException if temperature keywords are missing or
     * contradictory
     */
    void InputFileReader::_validateThermostat(
        const SimulationBoxSettings& simBoxSettings,
        const ThermostatSettings&    thermostatSettings
    ) const
    {
        const auto thermostatType    = thermostatSettings.get_thermostatType();
        const auto targetTempDefined = getKeywordSet("temp");
        const auto startTempDefined  = getKeywordSet("start_temp");
        const auto endTempDefined    = getKeywordSet("end_temp");

        if (thermostatType != ThermostatType::NONE)
        {
            if (!targetTempDefined && !endTempDefined)
            {
                throw exc::InputFileException(
                    std::format(
                        "Target or end temperature not set for {} thermostat",
                        ThermostatTypeMeta::toString(thermostatType)
                    )
                );
            }

            if (targetTempDefined && endTempDefined)
            {
                throw exc::InputFileException(
                    std::format(
                        "Both target and end temperature set for {} "
                        "thermostat. "
                        "They are mutually exclusive as they are treated as "
                        "synonyms",
                        ThermostatTypeMeta::toString(thermostatType)
                    )
                );
            }
        }

        if (simBoxSettings.get_initializeVelocities() !=
                InitVelocities::FALSE &&
            !targetTempDefined && !startTempDefined && !endTempDefined)
            throw exc::InputFileException(
                "Initializing velocities requires temp, start_temp, or end_temp"
            );
    }

    /**
     * @brief validates manostat keyword dependencies
     *
     * @throws exc::InputFileException if a manostat is selected without
     * `pressure`
     */
    void InputFileReader::_validateManostat(
        const ManostatSettings& manostatSettings,
        const TimingsSettings&  timings,
        JobType                 jobType
    ) const
    {
        const auto manostatType = manostatSettings.get_manostatType();

        if (manostatType == ManostatType::NONE)
            return;

        if (!getKeywordSet("pressure"))
        {
            throw exc::InputFileException(
                std::format(
                    "Pressure not set for {} manostat",
                    ManostatTypeMeta::toString(manostatType)
                )
            );
        }

        // only an MD job has a time step
        if (isMDJobType(jobType) &&
            timings.get_timeStep() > manostatSettings.get_tau())
        {
            throw exc::InputFileException(
                "The timestep must not exceed the manostat relaxation time"
            );
        }
    }

    /**
     * @brief validates cell-list dependencies
     *
     * @throws exc::InputFileException if an active cell list is incompatible
     * with the selected potential
     */
    void InputFileReader::_validateCellList(
        const Distance&        coulombRadiusCutoff,
        JobType                jobType,
        const GeneralSettings& generalSettings
    )
    {
        if (!generalSettings.isCellListActivated())
            return;

        if (isQMOnlyJobType(jobType))
            throw exc::InputFileException(
                "Cell lists are not available for pure QM simulations"
            );

        if (coulombRadiusCutoff <= Distance::zero())
            throw exc::InputFileException(
                "An active cell list requires rcoulomb to be greater than zero"
            );
    }

    /**
     * @brief validates cross-keyword dependencies for the reaction field long
     * range coulomb correction
     *
     * @throws exc::InputFileException if reaction-field Coulomb long-range
     * correction is selected but `rf_epsilon` is missing in the current input
     * file
     */
    void InputFileReader::_validateReactionFieldCoulomb(
        CoulombLongRangeType longRangeCorrection
    ) const
    {
        using enum CoulombLongRangeType;

        if (longRangeCorrection == REACTION_FIELD &&
            !getKeywordSet("rf_epsilon"))
        {
            throw exc::InputFileException(
                "Missing required keyword \"rf_epsilon\" in input file: it "
                "must "
                "be set when the Coulomb long-range correction is set to "
                "\"reaction-field\"."
            );
        }
    }

    /**
     * @brief validates ring-polymer keyword dependencies
     *
     * @throws exc::InputFileException if a ring-polymer job omits
     * `rpmd_n_replica`
     */
    void InputFileReader::_validateRingPolymer(JobType jobType) const
    {
        if (isRingPolymerMDActivated(jobType) &&
            !getKeywordSet("rpmd_n_replica"))
            throw exc::InputFileException(
                "Number of beads not set for ring polymer simulation"
            );
    }

}   // namespace input
