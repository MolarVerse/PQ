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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

#include "enums/qm.hpp"
#include "hybridSettings.hpp"
#include "orthorhombicBox.hpp"
#include "settings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d/vector3dClass.hpp"

#if !defined(_WIN32)
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdlib>
#endif

#include "atom.hpp"
#include "cp2kRunner.hpp"
#include "dftbplusRunner.hpp"
#include "exceptions.hpp"
#include "externalQMRunner.hpp"
#include "fileSettings.hpp"
#include "generalSettings.hpp"
#include "hybridConfigurator.hpp"
#include "molecule.hpp"
#include "orcaRunner.hpp"
#include "physicalData.hpp"
#include "pyscfRunner.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "throwWithMessage.hpp"
#include "turbomoleRunner.hpp"

namespace
{
    void writeFile(std::string_view fileName, std::string_view text)
    {
        auto file = std::ofstream(std::string(fileName));
        file << text;
    }

    std::string readFile(std::string_view fileName)
    {
        auto file   = std::ifstream(std::string(fileName));
        auto buffer = std::stringstream();
        buffer << file.rdbuf();
        return buffer.str();
    }

    class PeriodicDftbRunner : public QM::DFTBPlusRunner
    {
       public:
        explicit PeriodicDftbRunner(
            const QMSettings         &settings,
            const ExternalQMSettings &externalQMSettings
        );
    };

    PeriodicDftbRunner::PeriodicDftbRunner(
        const QMSettings         &settings,
        const ExternalQMSettings &externalQMSettings
    )
        : QM::DFTBPlusRunner(settings, externalQMSettings)
    {
        _setPeriodicity(molsys::Periodicity::XYZ);
    }

    class PeriodicCp2kRunner : public QM::Cp2kRunner
    {
       public:
        explicit PeriodicCp2kRunner(
            const QMSettings         &settings,
            const ExternalQMSettings &externalQMSettings
        );
    };

    PeriodicCp2kRunner::PeriodicCp2kRunner(
        const QMSettings         &settings,
        const ExternalQMSettings &externalQMSettings
    )
        : QM::Cp2kRunner(settings, externalQMSettings)
    {
        _setPeriodicity(molsys::Periodicity::XYZ);
    }

    class ExternalQMRunnerHarness : public QM::ExternalQMRunner
    {
       private:
        bool _sawStaleResults = false;

       public:
        using QM::ExternalQMRunner::ExternalQMRunner;
        void _writeCoordsFile(
            const molsys::SimulationBox & /*simBox*/
        ) override;

        void execute(
            const molsys::SimulationBox & /*simBox*/,
            const FileSettings &fileSettings,
            const HybridSettings & /*hybridSettings*/
        ) override;

        void runCommand(
            std::string_view command,
            std::string_view program
        ) const;

        [[nodiscard]] bool sawStaleResults() const;
    };

    void ExternalQMRunnerHarness::
        _writeCoordsFile(const molsys::SimulationBox & /*simBox*/)
    {
    }

    void ExternalQMRunnerHarness::execute(
        const molsys::SimulationBox & /*simBox*/,
        const FileSettings &fileSettings,
        const HybridSettings & /*hybridSettings*/
    )
    {
        _sawStaleResults =
            std::filesystem::exists(fileSettings.get_qmForcesTempFile()) ||
            std::filesystem::exists(fileSettings.get_qmChargesTempFile()) ||
            std::filesystem::exists(fileSettings.get_stressTensorTempFile());

        writeFile(fileSettings.get_qmForcesTempFile(), "0\n0 0 0\n");
        writeFile(fileSettings.get_qmChargesTempFile(), "0\n");
    }

    void ExternalQMRunnerHarness::runCommand(
        std::string_view command,
        std::string_view program
    ) const
    {
        _executeCommand(command, program);
    }

    bool ExternalQMRunnerHarness::sawStaleResults() const
    {
        return _sawStaleResults;
    }

    template <typename Runner>
    class CommandCaptureRunner : public Runner
    {
       private:
        mutable std::string _command;

       public:
        using Runner::Runner;
        [[nodiscard]]
        const std::string &getCommand() const;

       protected:
        void _executeCommand(
            std::string_view command,
            std::string_view program
        ) const override;
    };

    template <typename Runner>
    const std::string &CommandCaptureRunner<Runner>::getCommand() const
    {
        return _command;
    }

    template <typename Runner>
    void CommandCaptureRunner<Runner>::_executeCommand(
        std::string_view command,
        std::string_view /*program*/
    ) const
    {
        _command = command;
    }

}   // namespace

class ExternalQMRunnerTest : public testing::Test
{
   protected:
    std::filesystem::path                    _originalPath;
    std::filesystem::path                    _workPath;
    molsys::SimulationBox                    _simulationBox;
    physicalData::PhysicalData               _physicalData;
    Settings                                 _settings;
    std::unique_ptr<ExternalQMRunnerHarness> _runner;
    std::unique_ptr<QM::DFTBPlusRunner>      _dftbRunner;

    bool        _removeNetForce;
    std::string _dftbFile;

    static void _readForceFile(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const QMSettings           &settings,
        const std::string          &forceFileName
    );

    static void _readChargeFile(
        molsys::SimulationBox &simulationBox,
        const QMSettings      &settings,
        const std::string     &chargeFileName
    );

    // the virtual hooks are private in the concrete runners, but protected in
    // the base class this fixture is a friend of -> call them through the base
    static void _writeCoordsFile(
        QM::ExternalQMRunner  &runner,
        molsys::SimulationBox &simulationBox
    );

    static void _writePointChargeFile(
        QM::ExternalQMRunner  &runner,
        molsys::SimulationBox &simulationBox,
        const std::string     &pointChargeFileName
    );

    static void _readStressTensor(
        QM::ExternalQMRunner       &runner,
        molsys::Box                &box,
        physicalData::PhysicalData &physicalData,
        const std::string          &stressFileName
    );

    static void _setMoleculeChangedZone(bool changed);

    void SetUp() override;

    void TearDown() override;

    std::filesystem::path _configureQuotedScript(
        ExternalQMSettings &externalQMSettings
    ) const;
};

void ExternalQMRunnerTest::_readForceFile(
    molsys::SimulationBox      &simulationBox,
    physicalData::PhysicalData &physicalData,
    const QMSettings           &settings,
    const std::string          &forceFileName
)
{
    QM::ExternalQMRunner::_readForceFile(
        simulationBox,
        physicalData,
        settings,
        forceFileName
    );
}

void ExternalQMRunnerTest::_readChargeFile(
    molsys::SimulationBox &simulationBox,
    const QMSettings      &settings,
    const std::string     &chargeFileName
)
{
    QM::ExternalQMRunner::_readChargeFile(
        simulationBox,
        settings,
        chargeFileName
    );
}

void ExternalQMRunnerTest::_writeCoordsFile(
    QM::ExternalQMRunner  &runner,
    molsys::SimulationBox &simulationBox
)
{
    runner._writeCoordsFile(simulationBox);
}

void ExternalQMRunnerTest::_writePointChargeFile(
    QM::ExternalQMRunner  &runner,
    molsys::SimulationBox &simulationBox,
    const std::string     &pointChargeFileName
)
{
    runner._writePointChargeFile(simulationBox, pointChargeFileName);
}

void ExternalQMRunnerTest::_readStressTensor(
    QM::ExternalQMRunner       &runner,
    molsys::Box                &box,
    physicalData::PhysicalData &physicalData,
    const std::string          &stressFileName
)
{
    runner._readStressTensor(box, physicalData, stressFileName);
}

void ExternalQMRunnerTest::_setMoleculeChangedZone(bool changed)
{
    configurator::HybridConfigurator::_setMoleculeChangedZone(changed);
}

void ExternalQMRunnerTest::SetUp()
{
    _settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    _runner = std::make_unique<ExternalQMRunnerHarness>(
        _settings.qmSettings,
        _settings.externalQMSettings
    );
    _dftbRunner = std::make_unique<QM::DFTBPlusRunner>(
        _settings.qmSettings,
        _settings.externalQMSettings
    );
    _removeNetForce = _settings.qmSettings.get_removeNetForce();
    _originalPath   = std::filesystem::current_path();

    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    _workPath = std::filesystem::temp_directory_path() /
                ("pq external qm; " + std::to_string(stamp));
    ASSERT_TRUE(std::filesystem::create_directory(_workPath));
    std::filesystem::current_path(_workPath);

    _settings.qmSettings.set_removeNetForceByUser(false);
    _settings.qmSettings.set_qmLoopTimeLimitByUser(0.0 * s);
    _settings.generalSettings.set_jobTypeByUser(JobType::QM_MD);

    molsys::Atom atom;
    atom.set_name("H");
    molsys::Molecule molecule(MolType{0});
    _simulationBox.addMolecule({.molecule = molecule, .atoms = {atom}});

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simulationBox.setBox(orthoBox, false);
}

void ExternalQMRunnerTest::TearDown()
{
    std::filesystem::current_path(_originalPath);
    std::error_code error;
    std::filesystem::remove_all(_workPath, error);
    EXPECT_FALSE(error);
}

std::filesystem::path ExternalQMRunnerTest::_configureQuotedScript(
    ExternalQMSettings &externalQMSettings
) const
{
    const auto scriptDirectory =
        _workPath / "working path; $(touch qm-injected)";
    std::filesystem::create_directory(scriptDirectory);

    const auto *const scriptName = "runner's script; touch qm-injected; #";

    const auto scriptFile = scriptDirectory / scriptName;
    writeFile(scriptFile.string(), "");

    externalQMSettings.set_qmScriptFullPathByUser(scriptFile.string());
    externalQMSettings.finalize();

    return scriptFile;
}

TEST_F(ExternalQMRunnerTest, propagatesCommandFailure)
{
#if defined(_WIN32)
    try
    {
        _runner->runCommand("true", "External QM");
        FAIL() << "Expected command execution to be rejected on Windows";
    }
    catch (const exc::QMRunnerException &error)
    {
        EXPECT_THAT(error.what(), HasSubstr("not supported on Windows"));
    }
#else
    EXPECT_NO_THROW(_runner->runCommand("true", "External QM"));

    try
    {
        _runner->runCommand("false", "External QM");
        FAIL() << "Expected the failed command to throw";
    }
    catch (const exc::QMRunnerException &error)
    {
        EXPECT_THAT(
            error.what(),
            testing::HasSubstr("External QM command failed")
        );
    }
#endif
}

TEST_F(ExternalQMRunnerTest, quotesDftbCommandArguments)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    auto runner = CommandCaptureRunner<QM::DFTBPlusRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path      = _configureQuotedScript(settings.externalQMSettings);
    const auto inputFile = std::string("input file; touch qm-injected");
    settings.fileSettings.set_dftbFileByUser(inputFile);

    const HybridSettings hybridSettings;
    runner.execute(_simulationBox, settings.fileSettings, hybridSettings);

    EXPECT_EQ(
        std::format(
            "{} 0 0 0 {} {}",
            utilities::shellQuote(path.string()),
            utilities::shellQuote(inputFile),
            utilities::shellQuote(settings.fileSettings.get_pointChargeFile())
        ),
        runner.getCommand()
    );
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-injected"));
}

TEST_F(ExternalQMRunnerTest, quotesPyscfCommandArguments)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::PYSCF);
    auto runner = CommandCaptureRunner<QM::PySCFRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path = _configureQuotedScript(settings.externalQMSettings);

    const HybridSettings hybridSettings;
    runner.execute(_simulationBox, settings.fileSettings, hybridSettings);

    EXPECT_EQ(
        std::format(
            "python {} > {}",
            utilities::shellQuote(path.string()),
            utilities::shellQuote("pyscf.out")
        ),
        runner.getCommand()
    );
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-injected"));
}

TEST_F(ExternalQMRunnerTest, quotesTurbomoleCommandArguments)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner = CommandCaptureRunner<QM::TurbomoleRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path = _configureQuotedScript(settings.externalQMSettings);

    const HybridSettings hybridSettings;
    runner.execute(_simulationBox, settings.fileSettings, hybridSettings);

    EXPECT_EQ(
        std::format(
            "{} 0 1 0 {} {}",
            utilities::shellQuote(path.string()),
            utilities::shellQuote(settings.fileSettings.get_tmFile()),
            utilities::shellQuote(settings.fileSettings.get_pointChargeFile())
        ),
        runner.getCommand()
    );
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-injected"));
}

TEST_F(ExternalQMRunnerTest, removesStaleResultsBeforeExecution)
{
    writeFile(_settings.fileSettings.get_qmForcesTempFile(), "stale");
    writeFile(_settings.fileSettings.get_qmChargesTempFile(), "stale");
    writeFile(_settings.fileSettings.get_stressTensorTempFile(), "stale");

    const HybridSettings hybridSettings;
    EXPECT_NO_THROW(_runner->run(
        _simulationBox,
        _physicalData,
        molsys::Periodicity::NON_PERIODIC,
        _settings.fileSettings,
        hybridSettings
    ));
    EXPECT_FALSE(_runner->sawStaleResults());
    EXPECT_FALSE(
        std::filesystem::exists(_settings.fileSettings.get_stressTensorTempFile(
        ))
    );
}

TEST_F(ExternalQMRunnerTest, rejectsIncompleteForces)
{
    writeFile(_settings.fileSettings.get_qmForcesTempFile(), "0\n0 0\n");

    QMSettings settings;
    settings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    EXPECT_THROW_MSG(
        _readForceFile(
            _simulationBox,
            _physicalData,
            settings,
            _settings.fileSettings.get_qmForcesTempFile()
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS force file \"qm_forces\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsNonFiniteForces)
{
    writeFile(_settings.fileSettings.get_qmForcesTempFile(), "0\nnan 0 0\n");

    QMSettings settings;
    settings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    EXPECT_THROW_MSG(
        _readForceFile(
            _simulationBox,
            _physicalData,
            settings,
            _settings.fileSettings.get_qmForcesTempFile()
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS force file \"qm_forces\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsIncompleteCharges)
{
    molsys::Atom atom;
    atom.set_name("H");
    molsys::Molecule molecule(MolType{0});
    _simulationBox.addMolecule({.molecule = molecule, .atoms = {atom}});

    writeFile(_settings.fileSettings.get_qmChargesTempFile(), "0\n");

    QMSettings settings;
    settings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    EXPECT_THROW_MSG(
        _readChargeFile(
            _simulationBox,
            settings,
            _settings.fileSettings.get_qmChargesTempFile()
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS charge file \"qm_charges\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsNonFiniteCharges)
{
    writeFile(_settings.fileSettings.get_qmChargesTempFile(), "nan\n");

    QMSettings settings;
    settings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    EXPECT_THROW_MSG(
        _readChargeFile(
            _simulationBox,
            settings,
            _settings.fileSettings.get_qmChargesTempFile()
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS charge file \"qm_charges\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsIncompleteStressTensor)
{
    const auto &fileName = _settings.fileSettings.get_stressTensorTempFile();
    writeFile(fileName, "0 0 0\n0 0 0\n");

    EXPECT_THROW_MSG(
        _readStressTensor(
            *_dftbRunner,
            *_simulationBox.get_box(),
            _physicalData,
            fileName
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS stress tensor \"stress_tensor\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsNonFiniteStressTensor)
{
    writeFile(
        _settings.fileSettings.get_stressTensorTempFile(),
        "nan 0 0\n0 0 0\n0 0 0\n"
    );

    EXPECT_THROW_MSG(
        _readStressTensor(
            *_dftbRunner,
            *_simulationBox.get_box(),
            _physicalData,
            _settings.fileSettings.get_stressTensorTempFile()
        ),
        exc::QMRunnerException,
        "Incomplete DFTBPLUS stress tensor \"stress_tensor\""
    );
}

TEST_F(ExternalQMRunnerTest, rejectsUniaxialPeriodicity)
{
    const HybridSettings hybridSettings;
    EXPECT_THROW_MSG(
        _runner->run(

            _simulationBox,

            _physicalData,

            molsys::Periodicity::X,
            _settings.fileSettings,
            hybridSettings
        ),
        exc::QMRunnerException,
        "External QM runners only available for non- and 3D-periodic "
        "calculations."
    );
}

TEST_F(ExternalQMRunnerTest, rejectsBiaxialPeriodicity)
{
    const HybridSettings hybridSettings;
    EXPECT_THROW_MSG(
        _runner->run(

            _simulationBox,

            _physicalData,

            molsys::Periodicity::XY,
            _settings.fileSettings,
            hybridSettings
        ),
        exc::QMRunnerException,
        "External QM runners only available for non- and 3D-periodic "
        "calculations."
    );
}

TEST_F(ExternalQMRunnerTest, dftbExecuteRejectsMissingScript)
{
    const auto scriptDirectory = (_workPath / "no-such-directory").string();
    _settings.externalQMSettings.set_qmScriptFullPathByUser(
        scriptDirectory + "/this-script-does-not-exist.sh"
    );
    _settings.externalQMSettings.finalize();

    const HybridSettings hybridSettings;
    EXPECT_THROW_MSG(
        _dftbRunner
            ->execute(_simulationBox, _settings.fileSettings, hybridSettings),
        exc::InputFileException,
        std::format(
            "DFTB+ script file \"{}/this-script-does-not-exist.sh\" check "
            "return with status not Ok: NotFound.",
            scriptDirectory
        )
    );
}

TEST_F(ExternalQMRunnerTest, pyscfExecuteRejectsMissingScript)
{
    const auto scriptDirectory = (_workPath / "no-such-directory").string();

    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::PYSCF);
    auto runner =
        QM::PySCFRunner(settings.qmSettings, settings.externalQMSettings);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        scriptDirectory + "/this-script-does-not-exist.py"
    );
    settings.externalQMSettings.finalize();

    const HybridSettings hybridSettings;
    EXPECT_THROW_MSG(
        runner.execute(_simulationBox, settings.fileSettings, hybridSettings),
        exc::InputFileException,
        std::format(
            "PySCF script file \"{}/this-script-does-not-exist.py\" check "
            "return with status not Ok: NotFound.",
            scriptDirectory
        )
    );
}

TEST_F(ExternalQMRunnerTest, turbomoleExecuteRejectsMissingScript)
{
    const auto scriptDirectory = (_workPath / "no-such-directory").string();

    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner =
        QM::TurbomoleRunner(settings.qmSettings, settings.externalQMSettings);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        scriptDirectory + "/this-script-does-not-exist.sh"
    );
    settings.externalQMSettings.finalize();

    const HybridSettings hybridSettings;
    EXPECT_THROW_MSG(
        runner.execute(_simulationBox, settings.fileSettings, hybridSettings),
        exc::InputFileException,
        std::format(
            "Turbomole script file \"{}/this-script-does-not-exist.sh\" "
            "check return with status not Ok: NotFound.",
            scriptDirectory
        )
    );
}

namespace
{
    const auto NON_PERIODIC_COORDS = std::string(
        "3  C\n"
        "H  O  \n"
        "    1     1\t  0.000000000000\t  0.000000000000\t  0.000000000000\n"
        "    2     2\t  1.500000000000\t  2.250000000000\t -3.000000000000\n"
        "    3     1\t  0.500000000000\t  0.500000000000\t  0.500000000000\n"
    );

    const auto CELL_LINES = std::string(
        "           \t  0.000000000000\t  0.000000000000\t  0.000000000000\n"
        "           \t 10.000000000000\t  0.000000000000\t  0.000000000000\n"
        "           \t  0.000000000000\t 12.000000000000\t  0.000000000000\n"
        "           \t  0.000000000000\t  0.000000000000\t 14.000000000000\n"
    );

    const auto POINT_CHARGES = std::string(
        "  1.000000000000\t  2.000000000000\t  3.000000000000\t  "
        "0.500000000000\n"
        "  4.000000000000\t  5.000000000000\t  6.000000000000\t "
        "-0.800000000000\n"
    );

    std::string expectedTurbomolePointCharges()
    {
        const auto line = [](double x, double y, double z, double charge)
        {
            return std::format(
                "{:16.12f}\t{:16.12f}\t{:16.12f}\t{:16.12f}\n",
                (x * angstrom).numerical_value_in(bohr),
                (y * angstrom).numerical_value_in(bohr),
                (z * angstrom).numerical_value_in(bohr),
                charge
            );
        };

        return line(1.0, 2.0, 3.0, 0.5) + line(4.0, 5.0, 6.0, -0.8);
    }
}   // namespace

class QMWriterTest : public ExternalQMRunnerTest
{
   protected:
    void SetUp() override;

    void _addAtom(const std::string &name, const Pos3D &position);

    void _addMolecule(
        molsys::HybridZone zone,
        bool               active,
        const Pos3D       &position,
        const Charge      &charge
    );

    void _addPointChargeMolecules();
};

void QMWriterTest::SetUp()
{
    ExternalQMRunnerTest::SetUp();

    // the fixture's atom "H" sits at the origin; add an O and a second H
    _addAtom("O", linalg::Vec3D{1.5, 2.25, -3.0} * angstrom);
    _addAtom("H", linalg::Vec3D{0.5, 0.5, 0.5} * angstrom);

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 12.0 * angstrom, 14.0 * angstrom}
    };
    _simulationBox.setBox(orthoBox, false);
}

void QMWriterTest::_addAtom(const std::string &name, const Pos3D &position)
{
    molsys::Atom atom;
    atom.set_name(name);
    atom.set_position(position);
    molsys::Molecule molecule(MolType{0});
    _simulationBox.addMolecule({.molecule = molecule, .atoms = {atom}});
}

void QMWriterTest::_addMolecule(
    molsys::HybridZone zone,
    bool               active,
    const Pos3D       &position,
    const Charge      &charge
)
{
    molsys::Atom atom;
    atom.set_name("X");
    atom.set_position(position);
    atom.set_partialCharge(charge);

    auto molecule = molsys::Molecule(MolType{0});
    molecule.set_hybridZone(zone);

    if (!active)
    {
        atom.set_isActive(false);
        molecule.set_isActive(false);
    }

    _simulationBox.addMolecule({.molecule = molecule, .atoms = {atom}});
}

void QMWriterTest::_addPointChargeMolecules()
{
    using enum molsys::HybridZone;

    _addMolecule(
        SMOOTHING,
        false,
        linalg::Vec3D{1.0, 2.0, 3.0} * angstrom,
        0.5 * elementary_charge
    );
    _addMolecule(
        POINT_CHARGE,
        false,
        linalg::Vec3D{4.0, 5.0, 6.0} * angstrom,
        -0.8 * elementary_charge
    );
    _addMolecule(
        OUTER,
        false,
        linalg::Vec3D{7.0, 8.0, 9.0} * angstrom,
        0.1 * elementary_charge
    );
    _addMolecule(
        POINT_CHARGE,
        true,
        linalg::Vec3D{1.0, 1.0, 1.0} * angstrom,
        0.3 * elementary_charge
    );
}

TEST_F(QMWriterTest, dftbCoordsOfAnIsolatedSystemUseTheClusterFlag)
{
    _writeCoordsFile(*_dftbRunner, _simulationBox);

    EXPECT_EQ(NON_PERIODIC_COORDS, readFile("coords"));
}

TEST_F(QMWriterTest, dftbCoordsOfAPeriodicSystemAppendTheCell)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    auto runner =
        PeriodicDftbRunner(settings.qmSettings, settings.externalQMSettings);

    _writeCoordsFile(runner, _simulationBox);

    auto expected = NON_PERIODIC_COORDS;
    expected.replace(0, 4, "3  S");
    EXPECT_EQ(expected + CELL_LINES, readFile("coords"));
}

TEST_F(QMWriterTest, dftbPointChargesAreOnlyTheInactiveSmoothingAndPointCharge)
{
    _addPointChargeMolecules();

    _writePointChargeFile(
        *_dftbRunner,
        _simulationBox,
        _settings.fileSettings.get_pointChargeFile()
    );

    EXPECT_EQ(
        POINT_CHARGES,
        readFile(_settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(QMWriterTest, dftbWithoutPointChargesLeavesNoFile)
{
    _addMolecule(
        molsys::HybridZone::OUTER,
        false,
        linalg::Vec3D{7.0, 8.0, 9.0} * angstrom,
        0.1 * elementary_charge
    );

    _writePointChargeFile(
        *_dftbRunner,
        _simulationBox,
        _settings.fileSettings.get_pointChargeFile()
    );

    EXPECT_FALSE(
        std::filesystem::exists(_settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(QMWriterTest, dftbEnablesPointChargesOnlyForTheExecutionThatWroteThem)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    auto runner = CommandCaptureRunner<QM::DFTBPlusRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path = _configureQuotedScript(settings.externalQMSettings);
    const auto suffix =
        [fileSettings = settings.fileSettings](int usePointCharges)
    {
        return std::format(
            " {} {} {}",
            usePointCharges,
            utilities::shellQuote(fileSettings.get_dftbFile()),
            utilities::shellQuote(fileSettings.get_pointChargeFile())
        );
    };

    _addPointChargeMolecules();

    const HybridSettings hybridSettings;
    _writePointChargeFile(
        runner,
        _simulationBox,
        settings.fileSettings.get_pointChargeFile()
    );
    runner.execute(_simulationBox, settings.fileSettings, hybridSettings);
    EXPECT_TRUE(runner.getCommand().ends_with(suffix(1)))
        << runner.getCommand();

    runner.execute(_simulationBox, settings.fileSettings, hybridSettings);
    EXPECT_TRUE(runner.getCommand().ends_with(suffix(0)))
        << runner.getCommand();
    EXPECT_TRUE(
        runner.getCommand().starts_with(utilities::shellQuote(path.string()))
    );
}

TEST_F(QMWriterTest, turbomoleCoordsAreInBohr)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner =
        QM::TurbomoleRunner(settings.qmSettings, settings.externalQMSettings);

    _writeCoordsFile(runner, _simulationBox);

    const auto line = [](double x, double y, double z, const std::string &name)
    {
        return std::format(
            "   {:16.12f}   {:16.12f}   {:16.12f}   {}\n",
            (x * angstrom).numerical_value_in(bohr),
            (y * angstrom).numerical_value_in(bohr),
            (z * angstrom).numerical_value_in(bohr),
            name
        );
    };

    EXPECT_EQ(
        "$coord\n" + line(0.0, 0.0, 0.0, "H") + line(1.5, 2.25, -3.0, "O") +
            line(0.5, 0.5, 0.5, "H") + "$end\n",
        readFile("coord")
    );
}

TEST_F(QMWriterTest, turbomolePointChargesAreInBohrAndOnlyTheOuterShells)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner =
        QM::TurbomoleRunner(settings.qmSettings, settings.externalQMSettings);
    _addPointChargeMolecules();

    _writePointChargeFile(
        runner,
        _simulationBox,
        _settings.fileSettings.get_pointChargeFile()
    );

    EXPECT_EQ(
        expectedTurbomolePointCharges(),
        readFile(_settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(QMWriterTest, turbomoleWithoutPointChargesLeavesNoFile)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner =
        QM::TurbomoleRunner(settings.qmSettings, settings.externalQMSettings);

    _writePointChargeFile(
        runner,
        _simulationBox,
        _settings.fileSettings.get_pointChargeFile()
    );

    EXPECT_FALSE(
        std::filesystem::exists(_settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(QMWriterTest, pyscfCoordsAreAnXyzFile)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::PYSCF);
    auto runner =
        QM::PySCFRunner(settings.qmSettings, settings.externalQMSettings);

    _writeCoordsFile(runner, _simulationBox);

    EXPECT_EQ(
        "3\n\n"
        "H    \t  0.000000000000\t  0.000000000000\t  0.000000000000\n"
        "O    \t  1.500000000000\t  2.250000000000\t -3.000000000000\n"
        "H    \t  0.500000000000\t  0.500000000000\t  0.500000000000\n",
        readFile("coords.xyz")
    );
}

#if !defined(_WIN32)
namespace
{
    class SlowExternalQMRunner : public QM::ExternalQMRunner
    {
       public:
        using QM::ExternalQMRunner::ExternalQMRunner;
        void _writeCoordsFile(
            const molsys::SimulationBox & /*simBox*/
        ) override;

        void execute(
            const molsys::SimulationBox & /*simBox*/,
            const FileSettings & /*fileSettings*/
            ,
            const HybridSettings & /*hybridSettings*/
        ) override;
    };

    void SlowExternalQMRunner::
        _writeCoordsFile(const molsys::SimulationBox & /*simBox*/)
    {
    }

    void SlowExternalQMRunner::execute(
        const molsys::SimulationBox & /*simBox*/,
        const FileSettings & /*fileSettings*/
        ,
        const HybridSettings & /*hybridSettings*/
    )
    {
        _executeCommand("sleep 3 && touch qm-finished", "External QM");
    }

    class InterruptibleQMRunner : public QM::ExternalQMRunner
    {
       public:
        using QM::ExternalQMRunner::ExternalQMRunner;
        void _writeCoordsFile(
            const molsys::SimulationBox & /*simBox*/
        ) override;
        void execute(
            const molsys::SimulationBox & /*simBox*/,
            const FileSettings & /*fileSettings*/,
            const HybridSettings & /*hybridSettings*/
        ) override;

        void runCommand(std::string_view command) const;
    };

    void InterruptibleQMRunner::
        _writeCoordsFile(const molsys::SimulationBox & /*simBox*/)
    {
    }

    void InterruptibleQMRunner::execute(
        const molsys::SimulationBox & /*simBox*/,
        const FileSettings & /*fileSettings*/,
        const HybridSettings & /*hybridSettings*/
    )
    {
    }

    void InterruptibleQMRunner::runCommand(std::string_view command) const
    {
        _executeCommand(command, "External QM");
    }
}   // namespace

TEST_F(ExternalQMRunnerTest, timeoutThrowsAndStopsTheQMProcess)
{
    Settings settings;
    settings.qmSettings.set_qmLoopTimeLimitByUser(1.0 * s);
    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    auto runner =
        SlowExternalQMRunner{settings.qmSettings, settings.externalQMSettings};

    try
    {
        const HybridSettings hybridSettings;
        runner.run(
            _simulationBox,
            _physicalData,
            molsys::Periodicity::NON_PERIODIC,
            settings.fileSettings,
            hybridSettings
        );
        FAIL() << "Expected the QM timeout to throw";
    }
    catch (const exc::QMRunnerException &error)
    {
        EXPECT_THAT(error.what(), testing::HasSubstr("timeout"));
    }

    std::this_thread::sleep_for(std::chrono::seconds(4));
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-finished"));
}

TEST_F(ExternalQMRunnerTest, interruptStopsTheQMProcessAndPQ)
{
    const auto runAndInterrupt = []
    {
        Settings settings;
        settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);

        auto interrupt = std::jthread{
            []
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                ::kill(::getpid(), SIGINT);
            }
        };

        InterruptibleQMRunner{settings.qmSettings, settings.externalQMSettings}
            .runCommand("echo $$ > qm-pid && sleep 3 && touch qm-finished");
        interrupt.join();
        std::_Exit(0);
    };

    EXPECT_EXIT(runAndInterrupt(), testing::KilledBySignal(SIGINT), "");

    auto pidFile = std::ifstream(_workPath / "qm-pid");
    auto pid     = pid_t{0};
    ASSERT_TRUE(pidFile >> pid);
    EXPECT_EQ(::killpg(pid, 0), -1);
    EXPECT_EQ(errno, ESRCH);

    std::this_thread::sleep_for(std::chrono::seconds(4));
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-finished"));
}
#endif

TEST_F(QMWriterTest, orcaCoordsAreXyzInAngstrom)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::ORCA);
    auto runner =
        QM::OrcaRunner(settings.qmSettings, settings.externalQMSettings);
    _writeCoordsFile(runner, _simulationBox);
    EXPECT_EQ(
        "3\n\nH 0.000000000000 0.000000000000 0.000000000000\n"
        "O 1.500000000000 2.250000000000 -3.000000000000\n"
        "H 0.500000000000 0.500000000000 0.500000000000\n",
        readFile("orca_coord.xyz")
    );
}

TEST_F(QMWriterTest, orcaWritesCountChargeAndPositionOnlyForInactiveShells)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::ORCA);
    auto runner =
        QM::OrcaRunner(settings.qmSettings, settings.externalQMSettings);
    _addPointChargeMolecules();
    _writePointChargeFile(
        runner,
        _simulationBox,
        settings.fileSettings.get_pointChargeFile()
    );
    EXPECT_EQ(
        "2\n0.500000000000 1.000000000000 2.000000000000 3.000000000000\n"
        "-0.800000000000 4.000000000000 5.000000000000 6.000000000000\n",
        readFile(settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(QMWriterTest, orcaRemovesStalePointChargesWhenTheShellBecomesEmpty)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::ORCA);
    auto runner =
        QM::OrcaRunner(settings.qmSettings, settings.externalQMSettings);
    writeFile(settings.fileSettings.get_pointChargeFile(), "stale");
    _writePointChargeFile(
        runner,
        _simulationBox,
        settings.fileSettings.get_pointChargeFile()
    );
    EXPECT_FALSE(
        std::filesystem::exists(settings.fileSettings.get_pointChargeFile())
    );
}

TEST_F(ExternalQMRunnerTest, orcaQuotesArgumentsAndResetsOnlyWhenRequired)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::ORCA);
    auto runner = CommandCaptureRunner<QM::OrcaRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path = _configureQuotedScript(settings.externalQMSettings);
    const auto changed =
        configurator::HybridConfigurator::getMoleculeChangedZone();
    settings.fileSettings.set_orcaFileByUser(
        "template's name; touch qm-injected"
    );
    settings.hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);
    _setMoleculeChangedZone(false);
    const auto expected = [&](int reset)
    {
        return std::format(
            "{} 0 {} 0 {} {}",
            utilities::shellQuote(path.string()),
            reset,
            utilities::shellQuote(settings.fileSettings.get_orcaFile()),
            utilities::shellQuote(settings.fileSettings.get_pointChargeFile())
        );
    };
    runner.execute(
        _simulationBox,
        settings.fileSettings,
        settings.hybridSettings
    );
    EXPECT_EQ(expected(1), runner.getCommand());
    runner.execute(
        _simulationBox,
        settings.fileSettings,
        settings.hybridSettings
    );
    EXPECT_EQ(expected(0), runner.getCommand());
    _setMoleculeChangedZone(true);
    runner.execute(
        _simulationBox,
        settings.fileSettings,
        settings.hybridSettings
    );
    EXPECT_EQ(expected(1), runner.getCommand());
    _setMoleculeChangedZone(false);
    settings.hybridSettings.set_smoothingByUser(SmoothingMethod::EXACT);
    runner.execute(
        _simulationBox,
        settings.fileSettings,
        settings.hybridSettings
    );
    EXPECT_EQ(expected(1), runner.getCommand());
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-injected"));
    _setMoleculeChangedZone(changed);
}

TEST_F(ExternalQMRunnerTest, orcaRejectsMissingScript)
{
    const auto scriptDirectory = (_workPath / "missing").string();

    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::ORCA);
    auto runner =
        QM::OrcaRunner(settings.qmSettings, settings.externalQMSettings);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        scriptDirectory + "/orca_rimp2.py"
    );
    settings.externalQMSettings.finalize();

    EXPECT_THROW_MSG(
        runner.execute(
            _simulationBox,
            settings.fileSettings,
            settings.hybridSettings
        ),
        exc::InputFileException,
        std::format(
            "ORCA script file \"{}/orca_rimp2.py\" check return with "
            "status not Ok: NotFound.",
            scriptDirectory
        )
    );
}

TEST_F(QMWriterTest, cp2kCoordsAreXyzInAngstromWithAnEmptyCommentLine)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::CP2K);
    auto runner =
        QM::Cp2kRunner(settings.qmSettings, settings.externalQMSettings);
    _writeCoordsFile(runner, _simulationBox);
    EXPECT_EQ(
        "3\n\nH 0.000000000000 0.000000000000 0.000000000000\n"
        "O 1.500000000000 2.250000000000 -3.000000000000\n"
        "H 0.500000000000 0.500000000000 0.500000000000\n",
        readFile("cp2k_coord.xyz")
    );
}

TEST_F(QMWriterTest, cp2kCoordsThatCannotBeWrittenAreAnError)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::CP2K);
    auto runner =
        QM::Cp2kRunner(settings.qmSettings, settings.externalQMSettings);

    // a directory of that name makes opening the file for writing fail
    std::filesystem::create_directory("cp2k_coord.xyz");

    EXPECT_THROW_MSG(
        _writeCoordsFile(runner, _simulationBox),
        exc::InputFileException,
        "Cannot write the CP2K coordinate file \"cp2k_coord.xyz\"."
    );
}

TEST_F(QMWriterTest, cp2kCoordsOfAPeriodicSystemCarryTheLatticeVectors)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::CP2K);
    auto runner =
        PeriodicCp2kRunner(settings.qmSettings, settings.externalQMSettings);
    _writeCoordsFile(runner, _simulationBox);
    EXPECT_EQ(
        "3\nLattice=\"10.000000000000 0.000000000000 0.000000000000 "
        "0.000000000000 12.000000000000 0.000000000000 0.000000000000 "
        "0.000000000000 14.000000000000\" pbc=\"T T T\"\n"
        "H 0.000000000000 0.000000000000 0.000000000000\n"
        "O 1.500000000000 2.250000000000 -3.000000000000\n"
        "H 0.500000000000 0.500000000000 0.500000000000\n",
        readFile("cp2k_coord.xyz")
    );
}

TEST_F(ExternalQMRunnerTest, cp2kQuotesArgumentsAndPassesNoPointCharges)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::CP2K);
    auto runner = CommandCaptureRunner<QM::Cp2kRunner>(
        settings.qmSettings,
        settings.externalQMSettings
    );
    const auto path = _configureQuotedScript(settings.externalQMSettings);
    settings.fileSettings.set_cp2kFileByUser(
        "template's name; touch qm-injected"
    );

    runner.execute(
        _simulationBox,
        settings.fileSettings,
        settings.hybridSettings
    );

    EXPECT_EQ(
        std::format(
            "{} 0 0 0 {} {}",
            utilities::shellQuote(path.string()),
            utilities::shellQuote(settings.fileSettings.get_cp2kFile()),
            utilities::shellQuote(settings.fileSettings.get_pointChargeFile())
        ),
        runner.getCommand()
    );
    EXPECT_FALSE(std::filesystem::exists(_workPath / "qm-injected"));
}

TEST_F(ExternalQMRunnerTest, cp2kRejectsMissingScript)
{
    const auto scriptDirectory = (_workPath / "missing").string();

    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::CP2K);
    auto runner =
        QM::Cp2kRunner(settings.qmSettings, settings.externalQMSettings);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        scriptDirectory + "/cp2k_dft.py"
    );
    settings.externalQMSettings.finalize();

    EXPECT_THROW_MSG(
        runner.execute(
            _simulationBox,
            settings.fileSettings,
            settings.hybridSettings
        ),
        exc::InputFileException,
        std::format(
            "CP2K script file \"{}/cp2k_dft.py\" check return with status "
            "not Ok: NotFound.",
            scriptDirectory
        )
    );
}
