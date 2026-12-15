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

#include "manostatSetup.hpp"

#include <algorithm>
#include <format>
#include <string>

#include "enums/jobType.hpp"
#include "enums/manostat.hpp"
#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "manostat.hpp"
#include "manostatSettings.hpp"
#include "mdEngine.hpp"
#include "qmCapableEngine.hpp"
#include "qmRunner.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace setup
{

    /**
     * @brief wrapper for setupManostat
     *
     * @param engine
     */
    void setupManostat(engine::Engine &engine)
    {
        if (!isMDJobType(engine.getSettings().generalSettings.get_jobType()))
            return;

        out::LogOutput::get().writeSetup("Manostat", true);

        ManostatSetup manostatSetup(dynamic_cast<engine::MDEngine &>(engine));
        manostatSetup.setup();
    }

    /**
     * @brief Construct a new Manostat Setup:: Manostat Setup object
     *
     * @param engine
     */
    ManostatSetup::ManostatSetup(engine::MDEngine &engine) : _engine(engine) {}

    /**
     * @brief setup manostat
     *
     * @note the base class manostat does not apply any pressure coupling to the
     * system and therefore it represents the none manostat.
     */
    void ManostatSetup::setup()
    {
        using enum ManostatType;

        const auto &manostatSettings = _engine.getSettings().manostatSettings;

        if (manostatSettings.isBerendsenBased() &&
            manostatSettings.get_virial() == VirialType::ATOMIC &&
            std::ranges::any_of(
                _engine.get_simulationBox().getMolecules(),
                [](const auto &molecule)
                { return molecule.getNumberOfAtoms() > 1; }
            ))
        {
            const std::string warning =
                "Atomic virial is inconsistent with molecular scaling for "
                "multi-atom molecules. Recommended: virial = molecular. "
                "Continuing with virial = atomic.";

            out::LogOutput::get().writeSetupWarning(warning, true);
        }

        validateIsotropyFixedAxisCombination();
        validateQMStress();
        _writeSetupInfo();
    }

    /**
     * @brief validate isotropy and fixed_axis combination
     *
     * @throws SetupException if semi-isotropic mode conflicts with fixed_axis
     */
    void ManostatSetup::validateIsotropyFixedAxisCombination() const
    {
        const auto &manostatSettings = _engine.getSettings().manostatSettings;

        const auto isotropy     = manostatSettings.get_isotropy();
        const auto fixedAxis    = manostatSettings.get_fixedAxis();
        const auto manostatType = manostatSettings.get_manostatType();

        if (manostatType != ManostatType::NONE && fixedAxis == FixedAxis::ALL)
        {
            throw exc::UserInputException(
                "Invalid combination: all axes cannot be fixed while a "
                "manostat is selected."
            );
        }

        if (isSemiIsotropic(isotropy) && fixedAxis != FixedAxis::NONE)
        {
            const auto anisoAxis = get2DAnisotropicAxis(isotropy);
            const auto allowedFixedAxis =
                static_cast<FixedAxis>(1U << anisoAxis);

            if (fixedAxis != allowedFixedAxis)
            {
                throw exc::UserInputException(
                    "Invalid combination: semi-isotropic pressure coupling "
                    "only allows fixing the anisotropic axis or none."
                );
            }
        }
    }

    /**
     * @brief check that a QM MD run with a manostat gets a QM stress tensor
     *
     * @details QM/MM is not affected: its QM region runs non-periodic and the
     * QM virial is taken from the forces.
     *
     * @throws UserInputException if a manostat is selected and the QM runner
     * gives no stress tensor
     */
    void ManostatSetup::validateQMStress() const
    {
        const auto &settings = _engine.getSettings();

        if (!isQMOnlyJobType(settings.generalSettings.get_jobType()))
        {
            return;
        }

        const auto &qmEngine =
            dynamic_cast<const engine::QMCapableEngine &>(_engine);

        if (qmEngine.getQMRunner()->hasStress())
        {
            return;
        }

        const auto program = utilities::toLowerCopy(
            QMMethodMeta::toString(settings.qmSettings.get_qmMethod())
        );

        if (settings.manostatSettings.get_manostatType() != ManostatType::NONE)
        {
            throw exc::UserInputException(
                std::format(
                    "qm_prog = {} gives no stress tensor, so PQ cannot "
                    "compute the QM part of the pressure. Use manostat = "
                    "none or a QM program that gives a stress: dftbplus "
                    "(periodic), ase-dftbplus, ase-xtb, mace or fennol.",
                    program
                )
            );
        }

        out::LogOutput::get().writeSetupWarning(
            std::format(
                "qm_prog = {} gives no stress tensor: the virial and pressure "
                "in the output do not include the QM part.",
                program
            ),
            true
        );
    }

    /**
     * @brief write setup info
     *
     */
    void ManostatSetup::_writeSetupInfo() const
    {
        const auto &manostatSettings = _engine.getSettings().manostatSettings;

        _writeManostatSelection(manostatSettings);

        if (manostatSettings.isBerendsenBased())
            _writeBerendsenSetup(manostatSettings);

        if (manostatSettings.get_manostatType() != ManostatType::NONE)
            _writeIsotropy(manostatSettings);
    }

    /**
     * @brief write manostat selection
     *
     */
    void ManostatSetup::_writeManostatSelection(
        const ManostatSettings &manostatSettings
    )
    {
        auto &logOutput = out::LogOutput::get();
        switch (manostatSettings.get_manostatType())
        {
            using enum ManostatType;

            case BERENDSEN:
                logOutput.writeSetupInfo("Berendsen manostat selected");
                break;

            case STOCHASTIC_RESCALING:
                logOutput.writeSetupInfo(
                    "Stochastic rescaling manostat selected"
                );
                break;

            case NONE: logOutput.writeSetupInfo("No manostat selected");
        }

        logOutput.writeEmptyLine();
    }

    /**
     * @brief write berendsen setup
     *
     */
    void ManostatSetup::_writeBerendsenSetup(const ManostatSettings &settings)
    {
        const auto pressure = settings.get_targetPressure();
        const auto tau      = settings.get_tau();
        const auto compr    = settings.get_compressibility();

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(
            std::format("Target pressure: {}", pressure.in(bar))
        );
        logOutput.writeSetupInfo(
            std::format("Relaxation time: {}", tau.in(ps))
        );
        logOutput.writeSetupInfo(
            std::format("Compressibility: {}", compr.in(per_bar))
        );
        logOutput.writeEmptyLine();
    }

    /**
     * @brief write isotropy setup
     *
     */
    void ManostatSetup::_writeIsotropy(const ManostatSettings &settings)
    {
        auto       &logOutput = out::LogOutput::get();
        const auto &isotropy  = settings.get_isotropy();

        switch (isotropy)
        {
            using enum Isotropy;

            case ISOTROPIC:
                logOutput.writeSetupInfo("Isotropy: isotropic");
                break;

            case SEMI_ISOTROPIC_XY:
            case SEMI_ISOTROPIC_XZ:
            case SEMI_ISOTROPIC_YZ:
            {
                std::string isoAxesStr;
                std::string anisoAxisStr;

                if (isotropy == SEMI_ISOTROPIC_XY)
                {
                    isoAxesStr   = "x, y";
                    anisoAxisStr = "z";
                }
                else if (isotropy == SEMI_ISOTROPIC_XZ)
                {
                    isoAxesStr   = "x, z";
                    anisoAxisStr = "y";
                }
                else if (isotropy == SEMI_ISOTROPIC_YZ)
                {
                    isoAxesStr   = "y, z";
                    anisoAxisStr = "x";
                }

                logOutput.writeSetupInfo(
                    std::format("Isotropy:         semi-isotropic")
                );
                logOutput.writeSetupInfo(
                    std::format("Anisotropic axis: {}", anisoAxisStr)
                );
                logOutput.writeSetupInfo(
                    std::format("Isotropic axes:   {}", isoAxesStr)
                );
                break;
            }

            case ANISOTROPIC:
                logOutput.writeSetupInfo("Isotropy: anisotropic");
                break;

            case FULL_ANISOTROPIC:
                logOutput.writeSetupInfo("Isotropy: full anisotropic");
                break;
        }

        logOutput.writeEmptyLine();
    }

    /**
     * @brief Get the Engine object
     *
     * @return MDEngine&
     */
    engine::MDEngine &ManostatSetup::getEngine() const { return _engine; }

}   // namespace setup
