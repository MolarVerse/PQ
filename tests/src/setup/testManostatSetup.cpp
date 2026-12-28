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

#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "atom.hpp"
#include "berendsenManostat.hpp"
#include "enums/manostat.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "manostat.hpp"
#include "manostatSettings.hpp"
#include "manostatSetup.hpp"
#include "molecule.hpp"
#include "outputMessages.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stochasticRescalingManostat.hpp"
#include "testSetup.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

namespace
{
    // gives the tests access to the static write functions of ManostatSetup
    class TestableManostatSetup : public setup::ManostatSetup
    {
       public:
        static void writeManostatSelection(const ManostatSettings &settings);

        static void writeBerendsenSetup(const ManostatSettings &settings);

        static void writeIsotropy(const ManostatSettings &settings);
    };

    void TestableManostatSetup::writeManostatSelection(
        const ManostatSettings &settings
    )
    {
        _writeManostatSelection(settings);
    }

    void TestableManostatSetup::writeBerendsenSetup(
        const ManostatSettings &settings
    )
    {
        _writeBerendsenSetup(settings);
    }

    void TestableManostatSetup::writeIsotropy(const ManostatSettings &settings)
    {
        _writeIsotropy(settings);
    }

    /**
     * @brief what a write function puts into a real log file, line by line
     */
    template <typename Writer>
    std::vector<std::string> writtenLines(Writer &&writer)
    {
        const std::string fileName     = "manostat-setup-write.log";
        const auto        removeResult = std::remove(fileName.c_str());
        if (removeResult != 0 && errno != ENOENT)
        {
            throw std::runtime_error(
                "Failed to remove existing log file: " + fileName
            );
        }

        auto &logOutput = out::LogOutput::get();
        logOutput.set_fileName(fileName);
        std::forward<Writer>(writer)();
        logOutput.close();

        std::ifstream            file(fileName);
        std::vector<std::string> lines;
        for (std::string line; std::getline(file, line);) lines.push_back(line);
        file.close();

        EXPECT_EQ(std::remove(fileName.c_str()), 0);
        return lines;
    }

    // a line as the log writes it: setup info is indented by out::OUTPUT
    std::string info(const std::string &text) { return out::OUTPUT + text; }
}   // namespace

TEST_F(TestSetup, setupManostatSkipsNonMDJobs)
{
    _settings->generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));
}

TEST_F(TestSetup, setupManostatNone)
{
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    setup::ManostatSetup manostatSetup(*_settings, _simulationBox);
    std::unique_ptr<manostat::Manostat> manostat;
    manostatSetup.setup(manostat);

    EXPECT_EQ(
        _settings->manostatSettings.get_manostatType(),
        ManostatType::NONE
    );
}

TEST_F(TestSetup, setupManostatBerendsen)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    // The manostat's concrete type is picked by the factory when the engine
    // is constructed, so settings must be configured before construction.
    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void
    ) dynamic_cast<const manostat::BerendsenManostat &>(manostatRef));
}

TEST_F(TestSetup, setupManostatNoneIsotropyDefaultsToIsotropic)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    setup::ManostatSetup manostatSetup(*_settings, _simulationBox);
    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(manostatSetup.setup(manostat));

    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void
    ) dynamic_cast<const manostat::BerendsenManostat &>(manostatRef));
}

TEST_F(TestSetup, setupManostatSemiIsotropicBerendsen)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::SEMI_ISOTROPIC_XY);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    const auto &manostatRef = *manostat;
    using SEMI              = manostat::SemiIsotropicBerendsenManostat;
    EXPECT_NO_THROW((void) dynamic_cast<const SEMI &>(manostatRef));
}

TEST_F(TestSetup, setupManostatAnisotropicBerendsen)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ANISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    const auto &manostatRef = *manostat;
    using ANISO             = manostat::AnisotropicBerendsenManostat;
    EXPECT_NO_THROW((void) dynamic_cast<const ANISO &>(manostatRef));
}

TEST_F(TestSetup, setupManostatFullAnisotropicBerendsen)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::FULL_ANISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    const auto &manostatRef = *manostat;
    using FULL_ANISO        = manostat::FullAnisotropicBerendsenManostat;
    EXPECT_NO_THROW((void) dynamic_cast<const FULL_ANISO &>(manostatRef));
}

TEST_F(TestSetup, setupManostatSStochasticRescaling)
{
    _settings->manostatSettings.set_manostatTypeByUser(
        ManostatType::STOCHASTIC_RESCALING
    );
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    using Stochastic        = manostat::StochasticRescalingManostat;
    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void) dynamic_cast<const Stochastic &>(manostatRef));
}

TEST_F(TestSetup, setupManostatSemiIsotropicSStochasticRescaling)
{
    _settings->manostatSettings.set_manostatTypeByUser(
        ManostatType::STOCHASTIC_RESCALING
    );
    _settings->manostatSettings.set_isotropyByUser(Isotropy::SEMI_ISOTROPIC_XY);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    using SEMI = manostat::SemiIsotropicStochasticRescalingManostat;
    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void) dynamic_cast<const SEMI &>(manostatRef));
}

TEST_F(TestSetup, setupManostatAnisotropicSStochasticRescaling)
{
    _settings->manostatSettings.set_manostatTypeByUser(
        ManostatType::STOCHASTIC_RESCALING
    );
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ANISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    using ANISO             = manostat::AnisotropicStochasticRescalingManostat;
    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void) dynamic_cast<const ANISO &>(manostatRef));
}

TEST_F(TestSetup, setupManostatFullAnisotropicSStochasticRescaling)
{
    _settings->manostatSettings.set_manostatTypeByUser(
        ManostatType::STOCHASTIC_RESCALING
    );
    _settings->manostatSettings.set_isotropyByUser(Isotropy::FULL_ANISOTROPIC);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    using FULL_ANISO = manostat::FullAnisotropicStochasticRescalingManostat;
    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void) dynamic_cast<const FULL_ANISO &>(manostatRef));
}

TEST_F(TestSetup, validateIsotropyFixedAxisCombinationSemiIsotropic)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::SEMI_ISOTROPIC_XY);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);

    // Fixing Z (anisotropic axis) is allowed
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::Z);
    std::unique_ptr<manostat::Manostat> manostat;
    setup::ManostatSetup manostatSetup(*_settings, _simulationBox);
    EXPECT_NO_THROW(manostatSetup.setup(manostat));

    // Fixing X or Y or XY should throw
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::X);
    EXPECT_THROW_MSG(
        manostatSetup.setup(manostat),
        exc::UserInputException,
        "Invalid combination: semi-isotropic pressure coupling only "
        "allows fixing the anisotropic axis or none."
    );

    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::XY);
    EXPECT_THROW_MSG(
        manostatSetup.setup(manostat),
        exc::UserInputException,
        "Invalid combination: semi-isotropic pressure coupling only "
        "allows fixing the anisotropic axis or none."
    );

    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::NONE);
}

TEST_F(TestSetup, validateFixedAxisThrowsWhenAllAxesFixedWithManostat)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::ALL);

    std::unique_ptr<manostat::Manostat> manostat;
    setup::ManostatSetup manostatSetup(*_settings, _simulationBox);
    EXPECT_THROW_MSG(
        manostatSetup.setup(manostat),
        exc::UserInputException,
        "Invalid combination: all axes cannot be fixed while a "
        "manostat is selected."
    );

    _settings->manostatSettings.set_manostatTypeByUser(
        ManostatType::STOCHASTIC_RESCALING
    );
    EXPECT_THROW_MSG(
        manostatSetup.setup(manostat),
        exc::UserInputException,
        "Invalid combination: all axes cannot be fixed while a "
        "manostat is selected."
    );

    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::NONE);
}

TEST_F(TestSetup, setupManostatWithFixedAxis)
{
    _settings->manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::XY);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->timings.set_numberOfStepsByUser(100U);
    _settings->finalize();

    std::unique_ptr<manostat::Manostat> manostat;
    EXPECT_NO_THROW(setup::setupManostat(*_settings, _simulationBox, manostat));

    const auto &manostatRef = *manostat;
    EXPECT_NO_THROW((void
    ) dynamic_cast<const manostat::BerendsenManostat &>(manostatRef));

    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::NONE);
}

TEST_F(TestSetup, setupMolecularManostatsWarnForAtomicVirial)
{
    molsys::Molecule          molecule{MolType{0}};
    std::vector<molsys::Atom> atoms;
    for (size_t i = 0; i < 2; ++i)
    {
        molsys::Atom atom;
        atom.set_mass(1.0 * g_per_mol);
        atoms.push_back(atom);
    }
    _simulationBox.addMolecule({.molecule = molecule, .atoms = atoms});
    _settings->manostatSettings.set_virialByUser(VirialType::ATOMIC);
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::NONE);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->manostatSettings.finalize(_settings->referenceSettings);
    const auto types = std::array{
        ManostatType::BERENDSEN,
        ManostatType::STOCHASTIC_RESCALING,
        ManostatType::NONE
    };
    for (const auto type : types)
    {
        _settings->manostatSettings.set_manostatTypeByUser(type);
        auto                &log         = out::LogOutput::get();
        const auto           logFileName = log.get_fileName();
        setup::ManostatSetup setup(*_settings, _simulationBox);
        testing::internal::CaptureStdout();
        std::unique_ptr<manostat::Manostat> manostat;
        EXPECT_NO_THROW(setup.setup(manostat));
        const auto output = testing::internal::GetCapturedStdout();
        log.close();

        std::ifstream     file(logFileName);
        std::stringstream logContents;
        logContents << file.rdbuf();
        file.close();
        for (const auto &text : {output, logContents.str()})
        {
            const auto warning = text.find("WARNING:");
            if (type == ManostatType::NONE)
            {
                EXPECT_EQ(warning, std::string::npos);
            }
            else
            {
                EXPECT_NE(warning, std::string::npos);
                if (warning != std::string::npos)
                {
                    EXPECT_EQ(
                        text.find("WARNING:", warning + 1),
                        std::string::npos
                    );
                }
                EXPECT_NE(text.find("virial = molecular"), std::string::npos);
                EXPECT_NE(text.find("Continuing"), std::string::npos);
            }
        }
        EXPECT_EQ(std::remove(logFileName.c_str()), 0);
    }
}

/* ---------- what the setup writes into the log ---------- */

TEST(TestManostatSetupOutput, selectionNamesTheManostat)
{
    const auto expectedText = std::vector<std::pair<ManostatType, std::string>>{
        {ManostatType::BERENDSEN, "Berendsen manostat selected"},
        {ManostatType::STOCHASTIC_RESCALING,
         "Stochastic rescaling manostat selected"},
        {ManostatType::NONE, "No manostat selected"}
    };

    for (const auto &[type, text] : expectedText)
    {
        SCOPED_TRACE(text);
        ManostatSettings settings;
        settings.set_manostatTypeByUser(type);

        const auto lines = writtenLines(
            [&settings]()
            { TestableManostatSetup::writeManostatSelection(settings); }
        );

        EXPECT_EQ(lines, (std::vector<std::string>{info(text), ""}));
    }
}

TEST(TestManostatSetupOutput, berendsenSetupWritesPressureTauAndCompressibility)
{
    ManostatSettings settings;
    settings.set_targetPressureByUser(300.0 * bar);
    settings.set_tauByUser(0.2 * ps);
    settings.set_compressibilityByUser(4.0 * per_bar);

    const auto lines =
        writtenLines([&settings]()
                     { TestableManostatSetup::writeBerendsenSetup(settings); });

    EXPECT_EQ(
        lines,
        (std::vector<std::string>{
            info("Target pressure: 300 bar"),
            info("Relaxation time: 0.2 ps"),
            info("Compressibility: 4 1/bar"),
            ""
        })
    );
}

TEST(TestManostatSetupOutput, relaxationTimeIsWrittenInPicosecondsForAnyUnit)
{
    ManostatSettings settings;
    settings.set_targetPressureByUser(1.0 * bar);
    settings.set_tauByUser(500.0 * fs);

    const auto lines =
        writtenLines([&settings]()
                     { TestableManostatSetup::writeBerendsenSetup(settings); });

    ASSERT_EQ(lines.size(), 4U);
    EXPECT_EQ(lines[1], info("Relaxation time: 0.5 ps"));
}

TEST(TestManostatSetupOutput, isotropyWritesOneLineForTheSimpleModes)
{
    const auto expectedText = std::vector<std::pair<Isotropy, std::string>>{
        {Isotropy::ISOTROPIC, "Isotropy: isotropic"},
        {Isotropy::ANISOTROPIC, "Isotropy: anisotropic"},
        {Isotropy::FULL_ANISOTROPIC, "Isotropy: full anisotropic"}
    };

    for (const auto &[isotropy, text] : expectedText)
    {
        SCOPED_TRACE(text);
        ManostatSettings settings;
        settings.set_isotropyByUser(isotropy);

        const auto lines =
            writtenLines([&settings]()
                         { TestableManostatSetup::writeIsotropy(settings); });

        EXPECT_EQ(lines, (std::vector<std::string>{info(text), ""}));
    }
}

TEST(TestManostatSetupOutput, semiIsotropicNamesTheAnisotropicAndIsotropicAxes)
{
    struct Case
    {
        Isotropy    isotropy;
        std::string anisotropicAxis;
        std::string isotropicAxes;
    };

    const auto cases = std::vector<Case>{
        {.isotropy        = Isotropy::SEMI_ISOTROPIC_XY,
         .anisotropicAxis = "z",
         .isotropicAxes   = "x, y"},
        {.isotropy        = Isotropy::SEMI_ISOTROPIC_XZ,
         .anisotropicAxis = "y",
         .isotropicAxes   = "x, z"},
        {.isotropy        = Isotropy::SEMI_ISOTROPIC_YZ,
         .anisotropicAxis = "x",
         .isotropicAxes   = "y, z"}
    };

    for (const auto &[isotropy, anisotropicAxis, isotropicAxes] : cases)
    {
        SCOPED_TRACE(isotropicAxes);
        ManostatSettings settings;
        settings.set_isotropyByUser(isotropy);

        const auto lines =
            writtenLines([&settings]()
                         { TestableManostatSetup::writeIsotropy(settings); });

        EXPECT_EQ(
            lines,
            (std::vector<std::string>{
                info("Isotropy:         semi-isotropic"),
                info("Anisotropic axis: " + anisotropicAxis),
                info("Isotropic axes:   " + isotropicAxes),
                ""
            })
        );
    }
}

TEST_F(TestSetup, setupWritesSelectionParametersAndIsotropyInOrder)
{
    _settings->manostatSettings.set_isotropyByUser(Isotropy::ISOTROPIC);
    _settings->manostatSettings.set_fixedAxisByUser(FixedAxis::NONE);
    _settings->manostatSettings.set_targetPressureByUser(300.0 * bar);
    _settings->manostatSettings.set_tauByUser(0.2 * ps);
    _settings->manostatSettings.set_compressibilityByUser(4.0 * per_bar);
    _settings->manostatSettings.finalize(_settings->referenceSettings);

    const auto expectedByType =
        std::vector<std::pair<ManostatType, std::vector<std::string>>>{
            {ManostatType::BERENDSEN,
             {info("Berendsen manostat selected"),
              "",
              info("Target pressure: 300 bar"),
              info("Relaxation time: 0.2 ps"),
              info("Compressibility: 4 1/bar"),
              "",
              info("Isotropy: isotropic"),
              ""}},
            {ManostatType::STOCHASTIC_RESCALING,
             {info("Stochastic rescaling manostat selected"),
              "",
              info("Target pressure: 300 bar"),
              info("Relaxation time: 0.2 ps"),
              info("Compressibility: 4 1/bar"),
              "",
              info("Isotropy: isotropic"),
              ""}},
            {ManostatType::NONE, {info("No manostat selected"), ""}}
        };

    for (const auto &[type, expected] : expectedByType)
    {
        SCOPED_TRACE(static_cast<int>(type));
        _settings->manostatSettings.set_manostatTypeByUser(type);

        auto             &log      = out::LogOutput::get();
        const std::string fileName = log.get_fileName();
        // Remove any existing log file before starting the test to ensure a
        // clean slate. If not present it will simply return a non-zero value,
        // which we ignore here.
        const auto _ = std::remove(fileName.c_str());

        setup::ManostatSetup setup(*_settings, _simulationBox);
        testing::internal::CaptureStdout();
        std::unique_ptr<manostat::Manostat> manostat;
        EXPECT_NO_THROW(setup.setup(manostat));
        testing::internal::GetCapturedStdout();
        log.close();

        std::ifstream            file(fileName);
        std::vector<std::string> lines;
        for (std::string line; std::getline(file, line);) lines.push_back(line);
        file.close();

        EXPECT_EQ(lines, expected);
        EXPECT_EQ(std::remove(fileName.c_str()), 0);
    }
}
