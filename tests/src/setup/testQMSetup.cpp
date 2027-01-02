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

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <string>

#include "dftbplusRunner.hpp"
#include "enums/qm.hpp"
#include "exceptions.hpp"
#include "externalQMRunner.hpp"
#include "generalSettings.hpp"
#include "physicalData.hpp"
#include "pyscfRunner.hpp"
#include "qmSettings.hpp"
#include "qmSetup.hpp"
#include "qmmdEngine.hpp"
#include "simulationBox.hpp"
#include "testUtils.hpp"
#include "throwWithMessage.hpp"
#include "turbomoleRunner.hpp"
#include "units/units.hpp"

namespace
{
    class DefaultExternalQMRunner : public QM::ExternalQMRunner
    {
       public:
        explicit DefaultExternalQMRunner(
            const QMSettings         &qmSettings,
            const ExternalQMSettings &externalQMSettings
        );

        void execute(
            const molsys::SimulationBox & /*simBox*/,
            const FileSettings & /*fileSettings*/,
            const HybridSettings & /*hybridSettings*/
        ) override;

        // the optional hooks are protected -> expose the base defaults
        void callWritePointChargeFile(molsys::SimulationBox &simulationBox);

        void callReadStressTensor(
            molsys::Box                &box,
            physicalData::PhysicalData &physicalData
        );

       protected:
        void _writeCoordsFile(
            const molsys::SimulationBox & /*simBox*/
        ) override;
    };

    DefaultExternalQMRunner::DefaultExternalQMRunner(
        const QMSettings         &qmSettings,
        const ExternalQMSettings &externalQMSettings
    )
        : QM::ExternalQMRunner(qmSettings, externalQMSettings)
    {
    }

    void DefaultExternalQMRunner::execute(
        const molsys::SimulationBox & /*simBox*/,
        const FileSettings & /*fileSettings*/,
        const HybridSettings & /*hybridSettings*/
    )
    {
    }

    void DefaultExternalQMRunner::callWritePointChargeFile(
        molsys::SimulationBox &simulationBox
    )
    {
        _writePointChargeFile(simulationBox, "point_charges");
    }

    void DefaultExternalQMRunner::callReadStressTensor(
        molsys::Box                &box,
        physicalData::PhysicalData &physicalData
    )
    {
        _readStressTensor(box, physicalData, "stress_tensor");
    }

    void DefaultExternalQMRunner::
        _writeCoordsFile(const molsys::SimulationBox & /*simBox*/)
    {
    }

    // the full path variant is valid for all build types (including
    // singularity and static builds)
    void setBuildCompatibleQMScript(ExternalQMSettings &externalQMSettings)
    {
        externalQMSettings.set_qmScriptFullPathByUser("test");
        externalQMSettings.finalize();
    }

}   // namespace

TEST(TestQMSetup, defaultExternalRunnerHooksAreOptional)
{
    QMSettings                 qmSettings;
    ExternalQMSettings         externalQMSettings;
    DefaultExternalQMRunner    runner{qmSettings, externalQMSettings};
    molsys::SimulationBox      simBox;
    physicalData::PhysicalData physicalData;

    EXPECT_NO_THROW(runner.callWritePointChargeFile(simBox));
    EXPECT_NO_THROW(runner.callReadStressTensor(*simBox.get_box(), physicalData)
    );
}

TEST(TestQMSetup, resolvesBundledQMScript)
{
#ifdef PQ_TEST_NO_BUNDLED_SCRIPTS
    GTEST_SKIP() << "static and Singularity builds need qm_script_full_path";
#endif

    ExternalQMSettings externalQMSettings;
    externalQMSettings.set_qmScriptByUser("pyscf_hf.py");
    externalQMSettings.finalize();
    const auto script = externalQMSettings.get_qmScript();

    EXPECT_EQ(std::filesystem::path(script).filename(), "pyscf_hf.py");
    EXPECT_TRUE(std::filesystem::is_regular_file(script));

    if (const auto *expected = std::getenv("PQ_TEST_EXPECTED_SCRIPT_DIR"))
    {
        EXPECT_EQ(
            std::filesystem::path(script).parent_path(),
            std::filesystem::path(expected)
        );
    }
}

TEST(TestQMSetup, setupDftbplus)
{
    Settings settings;
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);
    auto               setupQM = setup::QMSetup(engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    setBuildCompatibleQMScript(settings.externalQMSettings);
    setupQM.setup();

    test::checkType(*engine.getQMRunner(), typeid(QM::DFTBPlusRunner));

    settings.qmSettings.set_qmMethodByUser(QMMethod::NONE);

    ASSERT_THROW_MSG(
        setupQM.setup(),
        exc::InputFileException,
        "A QM based jobType was requested but no valid external program via "
        "\"qm_prog\" provided"
    );

    // the log is created by its first write
    static_cast<void>(std::remove("default.log"));
}

TEST(TestQMSetup, setupPySCF)
{
    Settings settings;
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);
    auto               setupQM = setup::QMSetup(engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::PYSCF);
    setBuildCompatibleQMScript(settings.externalQMSettings);
    setupQM.setup();

    test::checkType(*engine.getQMRunner(), typeid(QM::PySCFRunner));

    settings.qmSettings.set_qmMethodByUser(QMMethod::NONE);

    ASSERT_THROW_MSG(
        setupQM.setup(),
        exc::InputFileException,
        "A QM based jobType was requested but no valid external program via "
        "\"qm_prog\" provided"
    );

    // the log is created by its first write
    static_cast<void>(std::remove("default.log"));
}

TEST(TestQMSetup, setupPeriodicPySCF)
{
    Settings           settings;
    engine::QMMDEngine engine(settings);
    auto               setupQM = setup::QMSetup(engine, settings);

    settings.externalQMSettings.set_pyscfPeriodicByUser(true);
    settings.externalQMSettings.set_qmScriptFullPathByUser("pbc.py");
    settings.externalQMSettings.finalize();
    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);

    ASSERT_THROW_MSG(
        setupQM.setupQMMethod(),
        exc::InputFileException,
        "pyscf_periodic = true needs qm_prog = pyscf, not dftbplus."
    );

    settings.qmSettings.set_qmMethodByUser(QMMethod::PYSCF);
    setupQM.setupQMMethod();
    EXPECT_TRUE(engine.getQMRunner()->hasStress());

    static_cast<void>(std::remove("default.log"));
    setupQM.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    getline(file, line);
    getline(file, line);
    EXPECT_EQ(line, "         QM script: pbc.py");
    getline(file, line);
    EXPECT_EQ(line, "         PySCF cell: periodic, with stress tensor");
    file.close();

    static_cast<void>(std::remove("default.log"));
}

TEST(TestQMSetup, setupTurbomoleRunner)
{
    Settings settings;
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);
    auto               setupQM = setup::QMSetup(engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    setBuildCompatibleQMScript(settings.externalQMSettings);
    setupQM.setup();

    test::checkType(*engine.getQMRunner(), typeid(QM::TurbomoleRunner));

    settings.qmSettings.set_qmMethodByUser(QMMethod::NONE);

    ASSERT_THROW_MSG(
        setupQM.setup(),
        exc::InputFileException,
        "A QM based jobType was requested but no valid external program via "
        "\"qm_prog\" provided"
    );

    // the log is created by its first write
    static_cast<void>(std::remove("default.log"));
}

TEST(TestQMSetup, setupQMFull)
{
    Settings settings;
    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    setBuildCompatibleQMScript(settings.externalQMSettings);

    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    engine::QMMDEngine engine(settings);
    EXPECT_NO_THROW(setup::setupQM(engine));

    // the log is created by its first write
    static_cast<void>(std::remove("default.log"));
}

#ifdef WITH_ASE
TEST(TestQMSetup, setupQMMethodAseDftbPlus3ob3rdOrderNotSet)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    settings.dftbSettings.setSlakosTypeByUser(SlakosType::THREEOB);
    settings.finalize();

    EXPECT_EQ(settings.dftbSettings.get_useThirdOrderDftb(), true);
}

TEST(TestQMSetup, setupQMMethodAseDftbPlus3ob3rdOrderSetTrue)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    settings.dftbSettings.setSlakosTypeByUser(SlakosType::THREEOB);
    settings.finalize();

    EXPECT_EQ(settings.dftbSettings.get_useThirdOrderDftb(), true);
}

TEST(TestQMSetup, setupQMMethodAseDftbPlus3ob3rdOrderSetFalse)
{
    // this test has nothing to do with the current setup approach
    // it tests now basically the functionality of settings
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    settings.dftbSettings.setSlakosTypeByUser(SlakosType::THREEOB);
    settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    settings.finalize();

    EXPECT_EQ(settings.dftbSettings.get_useThirdOrderDftb(), false);
}

TEST(TestQMSetup, setupQMMethodAseDftbPlusMatsci)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    settings.dftbSettings.setSlakosTypeByUser(SlakosType::MATSCI);
    settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    settings.finalize();

    EXPECT_EQ(settings.dftbSettings.get_useThirdOrderDftb(), false);
}
#endif

TEST(TestQMSetup, setupQMMethodAseDftbPlusCustom)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    settings.timings.set_numberOfStepsByUser(100U);
    engine::QMMDEngine engine(settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    settings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);
    settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    settings.finalize();

    EXPECT_EQ(settings.dftbSettings.get_useThirdOrderDftb(), false);
}

TEST(TestQMSetup, setupQMLoopTimeLimitDefault)
{
    Settings settings;
    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    std::unique_ptr<engine::QMMDEngine> engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup qmSetup(*engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        "path/To/myQMScript"
    );
    settings.externalQMSettings.finalize();

    qmSetup.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "         QM runner: DFTBPLUS");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM script: path/To/myQMScript");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM looptime limit: 3600 s");

    const auto errorCode = std::remove("default.log");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.log";
}

TEST(TestQMSetup, setupQMLoopTimeLimitNegative)
{
    Settings                            settings;
    std::unique_ptr<engine::QMMDEngine> engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup qmSetup(*engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        "path/To/myQMScript"
    );
    settings.externalQMSettings.finalize();
    settings.qmSettings.set_qmLoopTimeLimitByUser(-1.2 * s);

    qmSetup.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "         QM runner: DFTBPLUS");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM script: path/To/myQMScript");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM looptime limit: unlimited");

    const auto errorCode = std::remove("default.log");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.log";
}

TEST(TestQMSetup, setupQMLoopTimeLimitZero)
{
    Settings                            settings;
    std::unique_ptr<engine::QMMDEngine> engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup qmSetup(*engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        "path/To/myQMScript"
    );
    settings.externalQMSettings.finalize();
    settings.qmSettings.set_qmLoopTimeLimitByUser(0 * s);

    qmSetup.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "         QM runner: DFTBPLUS");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM script: path/To/myQMScript");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM looptime limit: unlimited");

    const auto errorCode = std::remove("default.log");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.log";
}

TEST(TestQMSetup, setupQMLoopTimeLimitPositive)
{
    Settings                            settings;
    std::unique_ptr<engine::QMMDEngine> engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup qmSetup(*engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    settings.externalQMSettings.set_qmScriptFullPathByUser(
        "path/To/myQMScript"
    );
    settings.externalQMSettings.finalize();
    settings.qmSettings.set_qmLoopTimeLimitByUser(3.14 * s);

    qmSetup.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "         QM runner: DFTBPLUS");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM script: path/To/myQMScript");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(line, "         QM looptime limit: 3.14 s");

    const auto errorCode = std::remove("default.log");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.log";
}

TEST(TestQMSetup, setupQMRunnerFennol)
{
    Settings                            settings;
    std::unique_ptr<engine::QMMDEngine> _engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup _qmSetup(*_engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::FENNOL);
    settings.fennolSettings.set_fennolModelPathByUser(
        "path/To/fennol_model.fnx"
    );
    settings.fennolSettings.set_useGPUPreprocessingByUser(false);
    settings.generalSettings.set_floatingPointTypeByUser(FPType::FLOAT);

    _qmSetup.setupWriteInfo();

    std::ifstream file("default.log");
    std::string   line;
    getline(file, line);
    EXPECT_EQ(line, "         QM runner: FENNOL");
    getline(file, line);
    EXPECT_EQ(line, "");
    getline(file, line);
    EXPECT_EQ(
        line,
        "         Model path:               path/To/fennol_model.fnx"
    );
    getline(file, line);
    EXPECT_EQ(line, "         Using GPU pre-processing: false");
    getline(file, line);
    EXPECT_EQ(line, "         Using float64:            false");

    const auto errorCode = std::remove("default.log");
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: default.log";
}

TEST(TestQMSetup, setupQMRunnerUltrafast)
{
    Settings                            settings;
    std::unique_ptr<engine::QMMDEngine> engine =
        std::make_unique<engine::QMMDEngine>(settings);
    setup::QMSetup qmSetup(*engine, settings);

    settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    settings.maceSettings.set_maceModeByUser(MaceMode::ULTRAFAST);
    settings.maceSettings.set_maceNeighborSkinByUser(1.0 * angstrom);

    qmSetup.setupWriteInfo();

    std::ifstream     file("default.log");
    const std::string log{std::istreambuf_iterator<char>(file), {}};

#ifdef WITH_SYMMETRIX_CUDA
    EXPECT_TRUE(log.contains("Device:                cuda"));
#else
    EXPECT_TRUE(log.contains("Device:                cpu"));
#endif
    EXPECT_TRUE(log.contains("Neighbor list skin:    1 Å"));
    EXPECT_TRUE(log.contains(
        "QM looptime limit: not applied with mace_mode = ultrafast"
    ));

    EXPECT_EQ(std::remove("default.log"), 0);
}
