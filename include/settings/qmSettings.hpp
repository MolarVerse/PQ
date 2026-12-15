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

#ifndef SETTINGS__QM_SETTINGS_HPP
#define SETTINGS__QM_SETTINGS_HPP

#include <string>
#include <unordered_map>

#include "defaults.hpp"
#include "enums/qm.hpp"
#include "setting.hpp"

struct TestQMSetupAseUtil;
class ReferenceSettings;

/**
 * @brief Class for managing MACE settings
 *
 */
class MaceSettings
{
   private:
    Setting<MaceModel, "MaceModel">         _maceModel{MaceModel::MEDIUM};
    Setting<MaceModelType, "MaceModelType"> _maceModelType{
        MaceModelType::MACE_MP
    };
    Setting<MaceMode, "MaceMode">         _maceMode{MaceMode::ACCURATE};
    Setting<std::string, "MaceModelPath"> _maceModelPath{""};
    Setting<Distance, "MaceNeighborSkin"> _maceNeighborSkin{
        1.0 * mstd::units::angstrom
    };

    // should stay private to control testing behavior and prevent accidental
    // modification
    bool                   _useForTesting{false};
    static constexpr auto *_testModelTypeStr = "MACECalculator";

   public:
    SETTING_GETTER_AND_SETTER_BY_USER(_maceModel);
    SETTING_GETTER_AND_SETTER_BY_USER(_maceModelType);
    SETTING_GETTER_AND_SETTER_BY_USER(_maceMode);
    SETTING_GETTER_AND_SETTER_BY_USER(_maceNeighborSkin);
    SETTING_GETTER_AND_SETTER_BY_USER(_maceModelPath);

    [[nodiscard]] std::string get_maceModelName() const;
    [[nodiscard]] std::string get_maceModelTypeName() const;

    friend struct ::TestQMSetupAseUtil;
};

/**
 * @brief FennolSettings
 *
 * @details stores all information about the Fennol model and GPU preprocessing
 * settings
 *
 */
class FennolSettings
{
   private:
    Setting<std::string, "FennolModelPath">  _fennolModelPath{""};
    Setting<bool, "get_useGPUPreprocessing"> _useGPUPreprocessing{true};

   public:
    SETTING_GETTER_AND_SETTER_BY_USER(_fennolModelPath);
    SETTING_GETTER_AND_SETTER_BY_USER(_useGPUPreprocessing);
};

/**
 * @brief DftbSettings
 *
 * @details stores all information about the DFTB model and related settings
 *
 */
class DftbSettings
{
   private:
    Setting<SlakosType, "SlakosType">  _slakosType{SlakosType::NONE};
    Setting<std::string, "SlakosPath"> _slakosPath{""};
    Setting<bool, "UseThirdOrderDftb"> _useThirdOrderDftb{false};

    Setting<std::unordered_map<std::string, double>, "HubbardDerivs">
        _hubbardDerivs;

   public:
    void finalize(ReferenceSettings &referenceSettings);

    void setSlakosTypeByUser(SlakosType slakos);
    void setSlakosPathByUser(const std::string &path);
    void setSlakosTypeByUser(SlakosType slakos, bool resolveBuiltInPath);

    [[nodiscard]]
    std::optional<std::unordered_map<std::string, double>> getHubbardDerivs(
    ) const;

    SETTING_GETTER(_slakosType);
    SETTING_GETTER(_slakosPath);
    SETTING_GETTER_AND_SETTER_BY_USER(_useThirdOrderDftb);
    SETTING_SETTER_BY_USER(_hubbardDerivs);
    SETTING_IS_SET_BY_USER(_hubbardDerivs);
};

/**
 * @brief XtbSettings
 *
 * @details stores all information about the XTB method and related settings
 *
 */
class XtbSettings
{
   private:
    Setting<XtbMethod, "XtbMethod"> _xtbMethod{XtbMethod::GFN2};

   public:
    void finalize(ReferenceSettings &referenceSettings);

    SETTING_GETTER_AND_SETTER_BY_USER(_xtbMethod);
};

/**
 * @brief ExternalQMSettings
 *
 * @details stores all information about the external QM runner script and its
 * full path
 *
 */
class ExternalQMSettings
{
   private:
    Setting<std::string, "ExternalQMScript">         _qmScript{""};
    Setting<std::string, "ExternalQMScriptFullPath"> _qmScriptFullPath{""};
    Setting<bool, "PySCFPeriodic">                   _pyscfPeriodic{false};

   public:
    void finalize();

    SETTING_GETTER_AND_SETTER_BY_USER(_qmScript);
    SETTING_GETTER_AND_SETTER_BY_USER(_qmScriptFullPath);
    SETTING_GETTER_AND_SETTER_BY_USER(_pyscfPeriodic);
};

/**
 * @brief QMSettings
 *
 * @details stores all information about the external qm runner
 *
 */
class QMSettings
{
   private:
    Setting<QMMethod, "QMMethod"> _qmMethod{QMMethod::NONE};

    Setting<bool, "UseDispersionCorrection"> _useDispersionCorr{false};
    Setting<bool, "RemoveNetForce">          _removeNetForce{false};

    Setting<TimeMs, "QMLoopTimeLimit"> _qmLoopTimeLimit{
        defaults::QM_LOOP_TIME_LIMIT_DEFAULT
    };

   public:
    void finalize();

    [[nodiscard]] bool isExternalQMRunner() const;

    SETTING_GETTER_AND_SETTER_BY_USER(_qmMethod);
    SETTING_GETTER_AND_SETTER_BY_USER(_useDispersionCorr);
    SETTING_GETTER_AND_SETTER_BY_USER(_removeNetForce);
    SETTING_GETTER_AND_SETTER_BY_USER(_qmLoopTimeLimit);

    SETTING_IS_SET_BY_USER(_qmMethod);
};

#endif   // SETTINGS__QM_SETTINGS_HPP
