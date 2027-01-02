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

#include "QMInputParser.hpp"

#include <format>
#include <mstd/string.hpp>
#include <unordered_map>

#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "keyMetaData.hpp"
#include "keyRegistry.hpp"
#include "qmSettings.hpp"
#include "rangeValidator.hpp"
#include "referenceSettings.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace input
{

    /**
     * @brief Construct a new QMInputParser:: QMInputParser object
     *
     * @details following keywords are registered: 1) qm_prog "<string>" 2)
     * qm_script
     * "<string>"
     *
     * @param resolveBuiltInSlakosPath
     * @param referenceSettings Reference settings object used to manage and add
     * necessary reference files for the specified QM method.
     * @param qmSettings QM settings object used to configure and manage the
     * quantum mechanical method and its associated parameters.
     * @param maceSettings MACE settings object used to configure and manage the
     * MACE model and its associated parameters.
     * @param fennolSettings Fennol settings object used to configure and manage
     * the Fennol model and its associated parameters.
     * @param dftbSettings DFTB settings object used to configure and manage the
     * DFTB method and its associated parameters.
     * @param xtbSettings XTB settings object used to configure and manage the
     * XTB method and its associated parameters.
     * @param externalQMSettings External QM settings object used to configure
     * and manage any external QM scripts or methods.
     */
    QMInputParser::QMInputParser(
        bool                resolveBuiltInSlakosPath,
        ReferenceSettings  &referenceSettings,
        QMSettings         &qmSettings,
        MaceSettings       &maceSettings,
        FennolSettings     &fennolSettings,
        DftbSettings       &dftbSettings,
        XtbSettings        &xtbSettings,
        ExternalQMSettings &externalQMSettings
    )
        : _resolveBuiltInSlakosPath(resolveBuiltInSlakosPath),
          _referenceSettings(referenceSettings),
          _qmSettings(qmSettings),
          _maceSettings(maceSettings),
          _fennolSettings(fennolSettings),
          _dftbSettings(dftbSettings),
          _xtbSettings(xtbSettings),
          _externalQMSettings(externalQMSettings)
    {
        addQMMethodKey();
        addQMScriptKey();
        addQMScriptFullPathKey();
        addQMLoopTimeLimitKey();
        addDispersionKey();
        addRemoveNetForceKey();
        addMaceModelKey();
        addMaceModeKey();
        addMaceModelPathKey();
        addMaceNeighborSkinKey();
        addSlakosTypeKey();
        addSlakosPathKey();
        addThirdOrderKey();
        addHubbardDerivsKey();
        addXtbMethodKey();
        addFennolModelPathKey();
        addGPUPreprocessingKey();
        addPySCFPeriodicKey();
    }

    void QMInputParser::addQMMethodKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "qm_prog",
            .title = "QM Method",
            .description =
                "Specifies the quantum mechanical method to be used.",
        };

        const auto setValue = [this](QMMethod value)
        {
            _qmSettings->set_qmMethodByUser(value);

            switch (value)
            {
                case QMMethod::ASE_DFTBPLUS:
                case QMMethod::DFTBPLUS:
                    _referenceSettings->addReferenceFile(
                        ReferenceFiles::DFTBPLUS_FILE
                    );
                    break;
                case QMMethod::TURBOMOLE:
                    _referenceSettings->addReferenceFile(
                        ReferenceFiles::TURBOMOLE_FILE
                    );
                    break;
                case QMMethod::ORCA:
                    _referenceSettings->addReferenceFile(
                        ReferenceFiles::ORCA_FILE
                    );
                    break;
                case QMMethod::FENNOL:
                    _referenceSettings->addReferenceFile(
                        ReferenceFiles::FENNOL_FILE
                    );
                    break;
                case QMMethod::PYSCF:
                    _referenceSettings->addReferenceFile(
                        ReferenceFiles::PYSCF_FILE
                    );
                    break;
                case QMMethod::MACE:
                case QMMethod::ASE_XTB:
                case QMMethod::NONE: break;
            }
        };

        const auto finalize = [this](const std::string &value, QMMethod method)
        {
            if (method == QMMethod::MACE)
                parseMaceQMMethod(value);
        };

        getRegistry().registerKey(
            KeyRegistry<QMMethod>{
                .metadata   = metaData,
                .notAllowed = {QMMethod::NONE},
                .onSet      = setValue,
                .finalizer  = finalize,
            }
        );
    }

    void QMInputParser::addQMScriptKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "qm_script",
            .title       = "QM Script",
            .description = "Specifies the external QM script to be used.",
        };

        const auto setValue = [this](const std::string &value)
        { _externalQMSettings->set_qmScriptByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addQMScriptFullPathKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "qm_script_full_path",
            .title       = "QM Script Full Path",
            .description = "Specifies the full path to the external QM script.",
        };

        const auto setValue = [this](const std::string &value)
        { _externalQMSettings->set_qmScriptFullPathByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addQMLoopTimeLimitKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "qm_loop_time_limit",
            .title       = "QM Loop Time Limit",
            .description = "Specifies the time limit for the QM loop.",
            .unit        = "s",
        };

        const auto setValue = [this](double value)
        { _qmSettings->set_qmLoopTimeLimitByUser(value * s); };

        getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addDispersionKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "dispersion",
            .title       = "Dispersion Correction",
            .description = "Specifies whether to use dispersion correction.",
        };

        const auto setValue = [this](bool value)
        { _qmSettings->set_useDispersionCorrByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addRemoveNetForceKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "remove_net_force",
            .title       = "Remove Net Force",
            .description = "Specifies whether to remove the net force.",
        };

        const auto setValue = [this](bool value)
        { _qmSettings->set_removeNetForceByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addMaceModelKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "mace_model",
            .title       = "MACE Model",
            .description = "Specifies the MACE model to use.",
        };

        const auto setValue = [this](MaceModel value)
        { _maceSettings->set_maceModelByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<MaceModel>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addMaceModeKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "mace_mode",
            .title       = "MACE Mode",
            .description = "Specifies the MACE evaluation mode.",
        };

        const auto setValue = [this](MaceMode value)
        { _maceSettings->set_maceModeByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<MaceMode>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addMaceModelPathKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "mace_model_path",
            .title       = "MACE Model Path",
            .description = "Specifies the path to the external MACE model.",
        };

        const auto setValue = [this](const std::string &value)
        { _maceSettings->set_maceModelPathByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addMaceNeighborSkinKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "mace_neighbor_skin",
            .title = "MACE Neighbor Skin",
            .description =
                "Specifies the neighbor list skin for mace_mode = "
                "ultrafast.",
            .unit = "angstrom",
        };

        const auto setValue = [this](double value)
        { _maceSettings->set_maceNeighborSkinByUser(value * angstrom); };

        getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata   = metaData,
                .onSet      = setValue,
                .validators = {makeShared(PositiveGTEZeroDoubleValidator)}
            }
        );
    }

    void QMInputParser::addSlakosTypeKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "slakos",
            .title       = "SLAKOS Type",
            .description = "Specifies the SLAKOS type to use.",
        };

        const auto setValue = [this](SlakosType value)
        {
            switch (value)
            {
                case SlakosType::THREEOB:
                case SlakosType::MATSCI:
                    _dftbSettings->setSlakosTypeByUser(
                        value,
                        _resolveBuiltInSlakosPath
                    );
                    break;
                case SlakosType::CUSTOM:
                    _dftbSettings->setSlakosTypeByUser(value);
                    break;
                case SlakosType::NONE: break;
            }
        };

        getRegistry().registerKey(
            KeyRegistry<SlakosType>{
                .metadata   = metaData,
                .notAllowed = {SlakosType::NONE},
                .onSet      = setValue,
            }
        );
    }

    void QMInputParser::addSlakosPathKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "slakos_path",
            .title       = "SLAKOS Path",
            .description = "Specifies the path to the SLAKOS executable.",
        };

        const auto setValue = [this](const std::string &value)
        { _dftbSettings->setSlakosPathByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addThirdOrderKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "third_order",
            .title       = "Third Order DFTB",
            .description = "Specifies whether third order DFTB is used.",
        };

        const auto setValue = [this](bool value)
        { _dftbSettings->set_useThirdOrderDftbByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addHubbardDerivsKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "hubbard_derivs",
            .title = "Hubbard Derivatives",
            .description =
                "Specifies custom Hubbard Derivatives for the system.",
        };

        const auto setValue =
            [this](const std::unordered_map<std::string, double> &value)
        { _dftbSettings->set_hubbardDerivsByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::unordered_map<std::string, double>>{
                .metadata = metaData,
                .isArray  = true,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addXtbMethodKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "xtb_method",
            .title       = "xTB Method",
            .description = "Specifies the xTB method to be used.",
        };

        const auto setValue = [this](XtbMethod value)
        { _xtbSettings->set_xtbMethodByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<XtbMethod>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addFennolModelPathKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "fennol_model_path",
            .title       = "FeNNol Model Path",
            .description = "Specifies the path to the FeNNol model file.",
        };

        const auto setValue = [this](const std::string &value)
        { _fennolSettings->set_fennolModelPathByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addGPUPreprocessingKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "gpu_preprocessing",
            .title = "GPU Preprocessing",
            .description =
                "Specifies whether GPU pre-processing is enabled for FeNNol.",
        };

        const auto setValue = [this](bool value)
        { _fennolSettings->set_useGPUPreprocessingByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    void QMInputParser::addPySCFPeriodicKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "pyscf_periodic",
            .title = "PySCF Periodic",
            .description =
                "Specifies whether PySCF runs with the simulation cell and "
                "returns the stress tensor.",
        };

        const auto setValue = [this](bool value)
        { _externalQMSettings->set_pyscfPeriodicByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    /**
     * @brief parses the QM method if it starts with "mace"
     *
     * @param model
     *
     * @throws exc::InputFileException if the model is not recognized
     */
    void QMInputParser::parseMaceQMMethod(const std::string &model)
    {
        const auto modelTypeOpt = MaceModelTypeMeta::from_stringCaseInsensitive(
            utilities::toLowerAndReplaceDashesCopy(model)
        );

        if (!modelTypeOpt.has_value())
        {
            const auto allowedValues = mstd::join(
                MaceModelTypeMeta::spellingNames(),
                ", ",
                [](auto &&value) { return utilities::toLowerCopy(value); }
            );

            throw exc::InputFileException(
                std::format(
                    "Invalid mace type qm_method \"{}\" in input file.\n"
                    "Possible values are: {}",
                    model,
                    allowedValues
                )
            );
        }

        switch (modelTypeOpt.value())
        {
            case MaceModelType::MACE_MP:
                _referenceSettings->addReferenceFile(
                    ReferenceFiles::MACEMP_FILE
                );
                break;
            case MaceModelType::MACE_OFF:
                _referenceSettings->addReferenceFile(
                    ReferenceFiles::MACEOFF_FILE
                );
                break;
            case MaceModelType::MACE_ANICC:
                throw exc::InputFileException(
                    std::format(
                        "The mace ani model is not supported in this version "
                        "of PQ.\n"
                    )
                );
                break;
        }

        _maceSettings->set_maceModelTypeByUser(modelTypeOpt.value());
    }
}   // namespace input
