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

#include "qmSetup.hpp"

#include <format>
#include <string_view>

#include "engine.hpp"
#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "externalQMRunner.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "qmCapableEngine.hpp"
#include "qmSettings.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace setup
{

    /**
     * @brief constructor
     *
     * @param qmCapableEngine The QM-capable engine used to perform QM
     * calculations
     * @param settings The settings object containing all relevant QM, MACE,
     * Fennol, DFTB, XTB, external QM, and general settings required to
     * configure the QM setup.
     *
     */
    QMSetup::QMSetup(
        engine::QMCapableEngine &qmCapableEngine,
        const Settings          &settings
    )
        : _qmCapableEngine(qmCapableEngine), _settings(settings)
    {
    }

    /**
     * @brief wrapper to build QMSetup object and call setup
     *
     * @param engine
     * TODO(97gamjak): remove references as soon as qmsettings is in place
     */
    void setupQM(engine::Engine &engine)
    {
        if (!isQMActivated(engine.getSettings().generalSettings.get_jobType()))
            return;

        out::LogOutput::get().writeSetup("QM runner", true);

        // Try to cast to QMCapableEngine first (covers both QMMDEngine and
        // QMMMMDEngine)
        if (auto *qmCapableEngine =
                dynamic_cast<engine::QMCapableEngine *>(&engine))
        {
            const auto &settings = engine.getSettings();
            QMSetup     qmSetup(*qmCapableEngine, settings);
            qmSetup.setup();
        }
        else
        {
            throw exc::InputFileException(
                "QM setup requested but engine does not support QM capabilities"
            );
        }
    }

    /**
     * @brief setup QM-MD for all subtypes
     *
     */
    void QMSetup::setup()
    {
        setupQMMethod();

        setupWriteInfo();
    }

    /**
     * @brief setup the "QM" method of the system
     *
     * @throws exc::InputFileException if pyscf_periodic is set for another QM
     * program
     */
    void QMSetup::setupQMMethod()
    {
        const auto qmMethod = _settings->qmSettings.get_qmMethod();

        if (_settings->externalQMSettings.get_pyscfPeriodic() &&
            qmMethod != QMMethod::PYSCF)
        {
            throw exc::InputFileException(
                std::format(
                    "pyscf_periodic = true needs qm_prog = pyscf, not {}.",
                    utilities::toLowerCopy(QMMethodMeta::toString(qmMethod))
                )
            );
        }

        _qmCapableEngine.setQMRunner(
            _settings->qmSettings,
            _settings->maceSettings,
            _settings->fennolSettings,
            _settings->dftbSettings,
            _settings->xtbSettings,
            _settings->externalQMSettings,
            _settings->generalSettings
        );
    }

    /**
     * @brief write info about the QM setup
     *
     */
    void QMSetup::setupWriteInfo() const
    {
        using enum QMMethod;

        auto &logOutput = out::LogOutput::get();

        const auto qmMethod = _settings->qmSettings.get_qmMethod();
        const auto qmRunnerMessage =
            std::format("QM runner: {}", QMMethodMeta::toString(qmMethod));

        logOutput.writeSetupInfo(qmRunnerMessage);
        logOutput.writeEmptyLine();

        if (_settings->qmSettings.isExternalQMRunner())
        {
            const auto qmScript = _settings->externalQMSettings.get_qmScript();
            const auto qmScriptMessage = std::format("QM script: {}", qmScript);

            logOutput.writeSetupInfo(qmScriptMessage);
        }

        if (qmMethod == PYSCF)
        {
            const auto periodic =
                _settings->externalQMSettings.get_pyscfPeriodic();

            logOutput.writeSetupInfo(
                std::format(
                    "PySCF cell: {}",
                    periodic ? "periodic, with stress tensor" : "none"
                )
            );
        }

        if (qmMethod == MACE)
        {
            const auto modelType = _settings->maceSettings.get_maceModelType();
            const auto modelSize = _settings->maceSettings.get_maceModel();
            const auto modelPath = _settings->maceSettings.get_maceModelPath();
            const auto floatingPointStr =
                _settings->generalSettings.getFloatingPointPybindString();
            const auto *const useDisp =
                _settings->qmSettings.get_useDispersionCorr() ? "on" : "off";

            const auto modelTypeMsg = std::format(
                "Model type:            {}",
                MaceModelTypeMeta::toString(modelType)
            );
            const auto modelSizeMsg = std::format(
                "Model size:            {}",
                MaceModelMeta::toString(modelSize)
            );
            const auto modelPathMsg =
                std::format("Model path:            {}", modelPath);
            const auto fpMsg =
                std::format("Floating point type:   {}", floatingPointStr);
            const auto dispCorrMsg =
                std::format("Dispersion Correction: {}", useDisp);
            const auto modeMsg = std::format(
                "Evaluation mode:       {}",
                MaceModeMeta::toString(_settings->maceSettings.get_maceMode())
            );

            logOutput.writeSetupInfo(modelTypeMsg);
            logOutput.writeSetupInfo(modelSizeMsg);

            if (modelSize == MaceModel::CUSTOM)
                logOutput.writeSetupInfo(modelPathMsg);

            logOutput.writeSetupInfo(fpMsg);
            logOutput.writeSetupInfo(dispCorrMsg);
            logOutput.writeSetupInfo(modeMsg);

            if (_settings->maceSettings.get_maceMode() == MaceMode::ULTRAFAST)
            {
#ifdef WITH_SYMMETRIX_CUDA
                logOutput.writeSetupInfo("Device:                cuda");
#else
                logOutput.writeSetupInfo("Device:                cpu");
#endif
                const auto skin = _settings->maceSettings.get_maceNeighborSkin()
                                      .numerical_value_in(angstrom);
                logOutput.writeSetupInfo(
                    std::format("Neighbor list skin:    {} Å", skin)
                );
            }

            if (_settings->maceSettings.get_maceMode() == MaceMode::FAST)
            {
                logOutput.writeSetupInfo(
                    std::format(
                        "                       cuequivariance-accelerated "
                        "kernels; "
                        "results are not bit-identical to the e3nn reference "
                        "(use mace_mode = accurate for the exact reference)"
                    )
                );
            }
        }

        if (qmMethod == FENNOL)
        {
            using enum FPType;

            const auto modelPath =
                _settings->fennolSettings.get_fennolModelPath();
            const auto get_useGPUPreprocessing =
                _settings->fennolSettings.get_useGPUPreprocessing();
            const bool useFloat64 =
                _settings->generalSettings.get_floatingPointType() == DOUBLE;

            const auto modelPathMsg =
                std::format("Model path:               {}", modelPath);
            const auto gpuPreprocMsg = std::format(
                "Using GPU pre-processing: {}",
                get_useGPUPreprocessing
            );
            const auto fpMsg =
                std::format("Using float64:            {}", useFloat64);

            logOutput.writeSetupInfo(modelPathMsg);
            logOutput.writeSetupInfo(gpuPreprocMsg);
            logOutput.writeSetupInfo(fpMsg);
        }

        if (qmMethod == ASE_DFTBPLUS)
        {
            const auto slakosType = _settings->dftbSettings.get_slakosType();
            const auto slakosPath = _settings->dftbSettings.get_slakosPath();
            const auto thirdOrder =
                _settings->dftbSettings.get_useThirdOrderDftb();
            const auto hubbardDerivs =
                _settings->dftbSettings.getHubbardDerivs();
            const auto dispersion =
                _settings->qmSettings.get_useDispersionCorr();

            const auto slakosTypeMsg = std::format(
                "DFTB approach:        {}",
                SlakosTypeMeta::toString(slakosType)
            );
            const auto slakosPathMsg =
                std::format("sk file path:         {}", slakosPath);
            const auto dispersionMsg = std::format(
                "Dispersion is turned: {}",
                dispersion ? "on" : "off"
            );
            const auto thirdOrderMsg = std::format(
                "3rd order is turned:  {}",
                thirdOrder ? "on" : "off"
            );
            const auto threeOBThirdOrderMsg = std::format(
                "3ob approach has been chosen while disabling 3rd order DFTB. "
                "This setup is not recommended."
            );
            const auto threeOBHubbardDerivsMsg = std::format(
                "3ob approach has been chosen while setting custom Hubbard "
                "derivatives. This setup is not recommended."
            );

            logOutput.writeSetupInfo(slakosTypeMsg);
            logOutput.writeSetupInfo(slakosPathMsg);
            logOutput.writeSetupInfo(dispersionMsg);
            logOutput.writeSetupInfo(thirdOrderMsg);
            if (_settings->dftbSettings.is_hubbardDerivsSetByUser() &&
                hubbardDerivs.has_value())
            {
                const auto hubbardDerivsMsg = std::format(
                    "Hubbard derivatives:  {}",
                    utilities::toString(hubbardDerivs.value())
                );
                logOutput.writeSetupInfo(hubbardDerivsMsg);
            }

            // Warnings for non-recommended setups
            if (slakosType == SlakosType::THREEOB && !thirdOrder)
            {
                logOutput.writeEmptyLine();
                logOutput.writeSetupWarning(threeOBThirdOrderMsg, true);
            }

            if (slakosType == SlakosType::THREEOB &&
                _settings->dftbSettings.is_hubbardDerivsSetByUser())
            {
                logOutput.writeEmptyLine();
                logOutput.writeSetupWarning(threeOBHubbardDerivsMsg, true);
            }
        }

        if (qmMethod == ASE_XTB)
        {
            const auto xtbMethod = _settings->xtbSettings.get_xtbMethod();

            const auto xtbMethodMsg = std::format(
                "xTB Parametrization:   {}",
                XtbMethodMeta::toString(xtbMethod)
            );

            logOutput.writeSetupInfo(xtbMethodMsg);
        }

        const auto qm_loop_time_limit =
            _settings->qmSettings.get_qmLoopTimeLimit();

        auto qmLoopTimeLimitMsg = std::format(
            "QM looptime limit: {}",
            qm_loop_time_limit > 0 ? std::format("{}", qm_loop_time_limit.in(s))
                                   : "unlimited"
        );

        if (qmMethod == MACE &&
            _settings->maceSettings.get_maceMode() == MaceMode::ULTRAFAST)
        {
            qmLoopTimeLimitMsg =
                "QM looptime limit: not applied with mace_mode = ultrafast";
        }

        logOutput.writeEmptyLine();
        logOutput.writeSetupInfo(qmLoopTimeLimitMsg);
        logOutput.writeEmptyLine();
    }

}   // namespace setup
