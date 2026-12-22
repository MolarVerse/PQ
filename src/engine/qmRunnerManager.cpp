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

#include "qmRunnerManager.hpp"

#include <memory>
#include <utility>

#include "cp2kRunner.hpp"
#include "dftbplusRunner.hpp"
#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "orcaRunner.hpp"
#include "pyscfRunner.hpp"
#include "qmSettings.hpp"
#include "turbomoleRunner.hpp"

#ifdef WITH_ASE
#include "aseDftbRunner.hpp"
#include "aseFennolRunner.hpp"
#include "aseMaceRunner.hpp"
#include "aseXtbRunner.hpp"
#include "symmetrixMaceRunner.hpp"
#endif

namespace engine
{

    /**
     * @brief Create a QM runner based on the specified method
     *
     * @param qmSettings The QMSettings object containing the configuration for
     * the QM runner
     * @param maceSettings The MaceSettings object containing the configuration
     * for the MACE runner
     * @param fennolSettings The FennolSettings object containing the
     * configuration for the Fennol runner
     * @param xtbSettings The XtbSettings object containing the configuration
     * for the XTB runner
     * @param dftbSettings The DftbSettings object containing the configuration
     * for the DFTB+ runner
     * @param externalQMSettings The ExternalQMSettings object containing the
     * configuration for any external QM programs that may be used by the runner
     * @param generalSettings The GeneralSettings object containing the
     * configuration for general computational resources and execution
     * preferences
     *
     * @return std::shared_ptr<QM::QMRunner> Shared pointer to the created QM
     * runner
     *
     * @throws InputFileException if the method is not supported
     */
    std::shared_ptr<QM::QMRunner> QMRunnerManager::createQMRunner(
        const QMSettings         &qmSettings,
        const MaceSettings       &maceSettings,
        const FennolSettings     &fennolSettings,
        const DftbSettings       &dftbSettings,
        const XtbSettings        &xtbSettings,
        const ExternalQMSettings &externalQMSettings,
        const GeneralSettings    &generalSettings
    )
    {
        using enum QMMethod;

        switch (qmSettings.get_qmMethod())
        {
            case DFTBPLUS:
                return std::make_shared<QM::DFTBPlusRunner>(
                    qmSettings,
                    externalQMSettings
                );

            case ASE_DFTBPLUS:
                return createAseDftbRunner(qmSettings, dftbSettings);

            case ASE_XTB: return createAseXtbRunner(qmSettings, xtbSettings);

            case PYSCF:
                return std::make_shared<QM::PySCFRunner>(
                    qmSettings,
                    externalQMSettings
                );

            case TURBOMOLE:
                return std::make_shared<QM::TurbomoleRunner>(
                    qmSettings,
                    externalQMSettings
                );

            case ORCA:
                return std::make_shared<QM::OrcaRunner>(
                    qmSettings,
                    externalQMSettings
                );

            case CP2K:
                return std::make_shared<QM::Cp2kRunner>(
                    qmSettings,
                    externalQMSettings
                );

            case MACE:
                return createMaceRunner(
                    qmSettings,
                    maceSettings,
                    generalSettings
                );

            case FENNOL:
                return createAseFennolRunner(
                    qmSettings,
                    fennolSettings,
                    generalSettings
                );

            case NONE:
                throw exc::InputFileException(
                    "A QM based jobType was requested but no valid external "
                    "program via \"qm_prog\" provided"
                );
        }

        std::unreachable();
    }

    /**
     * @brief Create a MACE QM runner: Symmetrix for mace_mode = ultrafast,
     * otherwise ASE
     *
     * @return std::shared_ptr<QM::QMRunner> Shared pointer to the MACE runner
     * @throws exc::CompileTimeException if ASE was not enabled at compile time
     */
    std::shared_ptr<QM::QMRunner> QMRunnerManager::createMaceRunner(
        const QMSettings      &qmSettings,
        const MaceSettings    &maceSettings,
        const GeneralSettings &generalSettings
    )
    {
#ifdef WITH_ASE
        using enum MaceMode;

        switch (maceSettings.get_maceMode())
        {
            case ACCURATE:
            case FAST:
                return std::make_shared<QM::AseMaceRunner>(
                    qmSettings,
                    maceSettings,
                    generalSettings
                );

            case ULTRAFAST:
                return std::make_shared<QM::SymmetrixMaceRunner>(
                    qmSettings,
                    maceSettings,
                    generalSettings
                );
        }

        std::unreachable();
#else
        // to silence unused parameter warnings when ASE is not enabled
        (void) qmSettings;
        (void) maceSettings;
        (void) generalSettings;
        throw exc::CompileTimeException(
            "A MACE type QM method was requested but ASE was not enabled at "
            "compile time. Please recompile with ASE enabled to use MACE type "
            "QM methods using: -DBUILD_WITH_ASE=ON"
        );
#endif
    }

    /**
     * @brief Create an ASE DFTB+ QM runner
     *
     * @return std::shared_ptr<QM::QMRunner> Shared pointer to the ASE DFTB+
     * runner
     * @throws exc::CompileTimeException if ASE was not enabled at compile time
     */
    std::shared_ptr<QM::QMRunner> QMRunnerManager::createAseDftbRunner(
        const QMSettings   &qmSettings,
        const DftbSettings &dftbSettings
    )
    {
#ifdef WITH_ASE
        return std::make_shared<QM::AseDftbRunner>(qmSettings, dftbSettings);
#else
        // to silence unused parameter warnings when ASE is not enabled
        (void) qmSettings;
        (void) dftbSettings;
        throw exc::CompileTimeException(
            "The ASE DFTB+ QM method was requested but ASE was not enabled at "
            "compile time. Please recompile with ASE enabled to use ASE DFTB+ "
            "type QM methods using: -DBUILD_WITH_ASE=ON"
        );
#endif
    }

    /**
     * @brief Create an ASE xTB QM runner
     *
     * @return std::shared_ptr<QM::QMRunner> Shared pointer to the ASE xTB
     * runner
     * @throws exc::CompileTimeException if ASE was not enabled at compile time
     */
    std::shared_ptr<QM::QMRunner> QMRunnerManager::createAseXtbRunner(
        const QMSettings  &qmSettings,
        const XtbSettings &xtbSettings
    )
    {
#ifdef WITH_ASE
        const auto xtbMethod =
            XtbMethodMeta::toString(xtbSettings.get_xtbMethod());

        return std::make_shared<QM::AseXtbRunner>(qmSettings, xtbMethod);
#else
        // to silence unused parameter warnings when ASE is not enabled
        (void) qmSettings;
        (void) xtbSettings;
        throw exc::CompileTimeException(
            "The ASE xTB QM method was requested but ASE was not enabled at "
            "compile time. Please recompile with ASE enabled to use the ASE "
            "xTB type QM method using: -DBUILD_WITH_ASE=ON"
        );
#endif
    }

    /**
     * @brief Create an ASE FeNNol QM runner
     *
     * @return std::shared_ptr<QM::QMRunner> Shared pointer to the ASE FeNNol
     * runner
     * @throws exc::CompileTimeException if ASE was not enabled at compile time
     */
    std::shared_ptr<QM::QMRunner> QMRunnerManager::createAseFennolRunner(
        const QMSettings      &qmSettings,
        const FennolSettings  &fennolSettings,
        const GeneralSettings &generalSettings
    )
    {
#ifdef WITH_ASE
        return std::make_shared<QM::AseFennolRunner>(
            qmSettings,
            fennolSettings,
            generalSettings
        );
#else
        // to silence unused parameter warnings when ASE is not enabled
        (void) qmSettings;
        (void) fennolSettings;
        (void) generalSettings;
        throw exc::CompileTimeException(
            "The ASE FeNNol QM method was requested but ASE was not enabled at "
            "compile time. Please recompile with ASE enabled to use the ASE "
            "FeNNol type QM method using: -DBUILD_WITH_ASE=ON"
        );
#endif
    }

}   // namespace engine
