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

#include <limits>
#include <map>
#include <memory>
#include <string>

#include "constraintSettings.hpp"
#include "defaults.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "hessianSettings.hpp"
#include "inputFileReader.hpp"
#include "manostatSettings.hpp"
#include "optEngine.hpp"
#include "optimizerSettings.hpp"
#include "potentialSettings.hpp"
#include "qmSettings.hpp"
#include "simulationBoxSettings.hpp"
#include "thermostatSettings.hpp"
#include "throwWithMessage.hpp"
#include "timingsSettings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

class TestInputValidation : public ::testing::Test
{
   protected:
    Settings _settings;

    // the reader parses into its own settings, so that marking a keyword as
    // set does not change the values that a test put into _settings
    Settings                                _readerSettings;
    std::unique_ptr<engine::OptEngine>      _engine;
    std::unique_ptr<input::InputFileReader> _reader;

    void SetUp() override;

    void _setKeyword(const std::string &keyword);

    void _configureMDJob(JobType jobType);

    // the value checks moved out of the reader into Settings::validate(),
    // which runs after Settings::finalize()
    void _finalizeAndValidate();
};

void TestInputValidation::SetUp()
{
    _settings.generalSettings.set_jobTypeByUser(static_cast<JobType>(0));

    _settings.hessianSettings.set_optimizeBeforeHessianByUser(false);

    _settings.optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings.optimizerSettings.set_minLearningRateByUser(1.0e-15);
    _settings.optimizerSettings.set_maxLearningRateByUser(1.0);

    _settings.manostatSettings.set_manostatTypeByUser(ManostatType::NONE);
    _settings.manostatSettings.set_tauByUser(
        defaults::BERENDSEN_MANOSTAT_RELAX_TIME
    );

    _settings.kinetics.set_temperatureRampStepsByUser(0);
    _settings.kinetics.set_temperatureRampFrequencyByUser(1);
    _settings.thermostatSettings.set_relaxationTimeByUser(
        defaults::BERENDSEN_THERMOSTAT_RELAX_TIME
    );
    _settings.thermostatSettings.set_frictionByUser(
        defaults::LANGEVIN_THERMOSTAT_FRICTION
    );
    _settings.simulationBoxSettings.set_initializeVelocitiesByUser(
        InitVelocities::FALSE
    );

    _settings.potentialSettings.set_coulombLRTypeByUser(
        CoulombLongRangeType::SHIFTED
    );
    _settings.potentialSettings.setCoulombRadiusCutoffByUser(
        defaults::COULOMB_CUT_OFF_DEFAULT
    );

    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::NONE);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    _settings.fennolSettings.set_fennolModelPathByUser("");

    _engine = std::make_unique<engine::OptEngine>(_settings);
    _reader = std::make_unique<input::InputFileReader>(
        "input.in",
        _readerSettings,
        false,
        false
    );

    _readerSettings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);

    _settings.fileSettings.set_startFileByUser("start.rst");

    _settings.timings.set_timeStepByUser(0.5 * fs);
    _settings.timings.set_numberOfStepsByUser(100U);
}

void TestInputValidation::_setKeyword(const std::string &keyword)
{
    // a valid value for every keyword that the tests mark as set
    static const std::map<std::string, std::string> validValues = {
        {"end_temp", "300.0"},
        {"fennol_model_path", "model"},
        {"hubbard_derivs", "H:1.0"},
        {"mace_model_path", "model"},
        {"mace_neighbor_skin", "1.0"},
        {"nstep", "100"},
        {"pressure", "1.0"},
        {"qm_prog", "dftbplus"},
        {"rpmd_n_replica", "4"},
        {"slakos_path", "slakos"},
        {"start_temp", "300.0"},
        {"temp", "300.0"},
        {"third_order", "on"},
        {"timestep", "0.5"},
    };

    _reader->process({keyword, "=", validValues.at(keyword)});
}

void TestInputValidation::_configureMDJob(JobType jobType)
{
    _settings.generalSettings.set_jobTypeByUser(jobType);
    _settings.timings.set_numberOfStepsByUser(100U);
    _setKeyword("nstep");
    _setKeyword("timestep");
    if (jobType == JobType::QM_MD || jobType == JobType::RING_POLYMER_QM_MD)
        _setKeyword("qm_prog");
}

// the value checks moved out of the reader into Settings::validate(),
// which runs after Settings::finalize()
void TestInputValidation::_finalizeAndValidate()
{
    _reader->validateInputConfiguration(_settings);
    _settings.finalize();
    _settings.validate();
}

TEST_F(TestInputValidation, requiresNumberOfStepsForMD)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _setKeyword("timestep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "Job type MM_MD selected. Please set nstep in the input file."
    );
}

TEST_F(TestInputValidation, qmmmRejectsQMMethodsWithoutHybridSupport)
{
    _configureMDJob(JobType::QMMM_MD);
    _setKeyword("qm_prog");

    // ASE-DFTB+, MACE and FENNOL fail earlier on their own required keywords
    for (const auto method :
         {QMMethod::CP2K, QMMethod::PYSCF, QMMethod::ASE_XTB})
    {
        _settings.qmSettings.set_qmMethodByUser(method);

        ASSERT_THROW_MSG(
            _reader->validateInputConfiguration(_settings),
            exc::InputFileException,
            "QM method \"" + QMMethodMeta::toString(method) +
                "\" is not supported for hybrid type calculations. "
                "Supported QM methods are \"dftbplus\", \"turbomole\" and "
                "\"orca\"."
        );
    }

    for (const auto method :
         {QMMethod::DFTBPLUS, QMMethod::TURBOMOLE, QMMethod::ORCA})
    {
        _settings.qmSettings.set_qmMethodByUser(method);
        EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
    }
}

TEST_F(TestInputValidation, requiresNumberOfStepsForOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "Job type MM_OPT selected. Please set nstep in the input file."
    );
}

TEST_F(TestInputValidation, requiresNumberOfStepsForPreoptimizedHessian)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);
    _settings.hessianSettings.set_optimizeBeforeHessianByUser(true);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "Job type MM_HESSIAN selected. Please set nstep in the input file."
    );
}

TEST_F(TestInputValidation, hessianWithoutOptimizationNeedsNoTimings)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

/**
 * @brief a Hessian job without optimization sets neither timestep nor nstep:
 * validation, finalize and validate must not read the unset timings
 */
TEST_F(TestInputValidation, hessianWithoutOptimizationRunsWithUnsetTimings)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);
    _settings.timings = TimingsSettings();

    EXPECT_NO_THROW(_finalizeAndValidate());
    EXPECT_EQ(_settings.timings.get_numberOfSteps(), 0);
}

/**
 * @brief an optimization needs nstep but no timestep
 */
TEST_F(TestInputValidation, optimizationRunsWithoutTimeStep)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings = TimingsSettings();
    _settings.timings.set_numberOfStepsByUser(100U);
    _setKeyword("nstep");

    EXPECT_NO_THROW(_finalizeAndValidate());
}

/**
 * @brief a manostat is only compared with the time step of a job that has one;
 * a Hessian job with a manostat setting and no timestep is not rejected for the
 * missing time step
 */
TEST_F(TestInputValidation, manostatDoesNotNeedTimeStepOutsideMD)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_HESSIAN);
    _settings.timings = TimingsSettings();
    _settings.manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _setKeyword("pressure");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, requiresTimeStepForMD)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _setKeyword("nstep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "Molecular Dynamics job type MM_MD selected. Please set the time step "
        "in the input file."
    );
}

TEST_F(TestInputValidation, requiresPressureForManostat)
{
    _settings.manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Pressure not set for BERENDSEN manostat"
    );
}

TEST_F(TestInputValidation, rejectsUnstableManostatRelaxationTime)
{
    _configureMDJob(JobType::MM_MD);
    _settings.manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings.manostatSettings.set_tauByUser(0.0001 * ps);
    _setKeyword("pressure");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "The timestep must not exceed the manostat relaxation time"
    );
}

TEST_F(TestInputValidation, requiresQMProgramForQMJob)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::QM_MD);
    _setKeyword("nstep");
    _setKeyword("timestep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "QM job selected but the \"qm_prog\" keyword has not been set"
    );
}

TEST_F(TestInputValidation, requiresTemperatureForThermostat)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Target or end temperature not set for BERENDSEN thermostat"
    );
}

TEST_F(TestInputValidation, rejectsBothThermostatTemperatures)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _setKeyword("temp");
    _setKeyword("end_temp");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Both target and end temperature set for BERENDSEN thermostat. They "
        "are mutually exclusive as they are treated as synonyms"
    );
}

TEST_F(TestInputValidation, acceptsEndTemperatureForThermostat)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _settings.kinetics.set_endTemperatureByUser(toTemperature(300.0));
    _setKeyword("end_temp");

    EXPECT_NO_THROW(_finalizeAndValidate());
    EXPECT_EQ(_settings.kinetics.get_endTemperature(), toTemperature(300.0));
    EXPECT_EQ(_settings.kinetics.get_startTemperature(), toTemperature(300.0));
}

TEST_F(TestInputValidation, requiresTemperatureForVelocityInitialization)
{
    _configureMDJob(JobType::MM_MD);
    _settings.simulationBoxSettings.set_initializeVelocitiesByUser(
        InitVelocities::FORCE
    );

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Initializing velocities requires temp, start_temp, or end_temp"
    );
}

TEST_F(TestInputValidation, rejectsUnstableThermostatRelaxationTime)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::VELOCITY_RESCALING
    );
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));
    _settings.thermostatSettings.set_relaxationTimeByUser(0.0001 * ps);
    _setKeyword("temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "The timestep must not exceed the thermostat relaxation time"
    );
}

TEST_F(TestInputValidation, rejectsNonFiniteLangevinScale)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::LANGEVIN
    );
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));
    _settings.thermostatSettings.set_frictionByUser(
        std::numeric_limits<Frequency>::max()
    );
    _setKeyword("temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "Langevin thermostat parameters produce a non-finite random-force "
        "scale"
    );
}

TEST_F(TestInputValidation, rejectsNonFiniteLangevinRampScale)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::LANGEVIN
    );
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));
    _settings.kinetics.set_startTemperatureByUser(
        toTemperature(std::numeric_limits<double>::max())
    );
    _setKeyword("temp");
    _setKeyword("start_temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "Langevin thermostat parameters produce a non-finite random-force "
        "scale"
    );
}

TEST_F(TestInputValidation, rejectsCellListWithoutCoulombCutoff)
{
    _configureMDJob(JobType::MM_MD);
    _settings.generalSettings.activateCellListByUser();
    _settings.potentialSettings.setCoulombRadiusCutoffByUser(0.0 * angstrom);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "An active cell list requires rcoulomb to be greater than zero"
    );
}

TEST_F(TestInputValidation, rejectsCellListForPureQM)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::DFTBPLUS);
    _settings.generalSettings.activateCellListByUser();

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Cell lists are not available for pure QM simulations"
    );
}

TEST_F(TestInputValidation, rejectsZeroTemperatureForNoseHoover)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::NOSE_HOOVER
    );
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(0.0));
    _setKeyword("temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "Nose-Hoover target temperature must be greater than zero"
    );
}

TEST_F(TestInputValidation, acceptsZeroTemperatureForBerendsen)
{
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(0.0));
    _setKeyword("temp");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, rejectsTemperatureRampLongerThanSimulation)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _settings.kinetics.set_temperatureRampStepsByUser(200);
    _settings.kinetics.set_startTemperatureByUser(toTemperature(100.0));
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));

    _setKeyword("temp");
    _setKeyword("start_temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "Number of total simulation steps 100 is smaller than the number of "
        "temperature ramping steps 200"
    );
}

TEST_F(TestInputValidation, rejectsTemperatureRampFrequencyAboveRampSteps)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _settings.kinetics.set_temperatureRampStepsByUser(2);
    _settings.kinetics.set_temperatureRampFrequencyByUser(4);
    _settings.kinetics.set_startTemperatureByUser(toTemperature(100.0));
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));

    _setKeyword("temp");
    _setKeyword("start_temp");

    ASSERT_THROW_MSG(
        _finalizeAndValidate(),
        exc::InputFileException,
        "Temperature ramp frequency 4 is larger than the number of ramping "
        "steps 2"
    );
}

TEST_F(TestInputValidation, acceptsDefaultTemperatureRampLength)
{
    _configureMDJob(JobType::MM_MD);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );
    _settings.kinetics.set_temperatureRampFrequencyByUser(100);
    _settings.kinetics.set_startTemperatureByUser(toTemperature(100.0));
    _settings.kinetics.set_targetTemperatureByUser(toTemperature(300.0));
    _setKeyword("temp");
    _setKeyword("start_temp");

    EXPECT_NO_THROW(_finalizeAndValidate());
}

TEST_F(TestInputValidation, requiresReplicaCountForRingPolymer)
{
    _settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);
    _configureMDJob(JobType::RING_POLYMER_QM_MD);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Number of beads not set for ring polymer simulation"
    );
}

TEST_F(TestInputValidation, acceptsReplicaCountForRingPolymer)
{
    _configureMDJob(JobType::RING_POLYMER_QM_MD);
    _setKeyword("rpmd_n_replica");
    _settings.qmSettings.set_qmMethodByUser(QMMethod::TURBOMOLE);

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, requiresSlaterKosterSetForAseDftbPlus)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::NONE);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "ASE-DFTB+ requires slakos to be 3ob, matsci, or custom"
    );
}

TEST_F(TestInputValidation, requiresPathForCustomSlaterKosterParameters)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Custom Slater-Koster parameters require the \"slakos_path\" keyword"
    );
}

TEST_F(TestInputValidation, rejectsHubbardDerivativesWithoutThirdOrder)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    _setKeyword("slakos_path");
    _setKeyword("third_order");
    _setKeyword("hubbard_derivs");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "You have set custom Hubbard derivatives but disabled 3rd order DFTB. "
        "This setup is invalid."
    );
}

TEST_F(TestInputValidation, acceptsHubbardDerivativesWithThirdOrder)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(true);
    _setKeyword("slakos_path");
    _setKeyword("third_order");
    _setKeyword("hubbard_derivs");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, rejectsCustomThirdOrderWithoutHubbardDerivatives)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::CUSTOM);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(true);
    _setKeyword("slakos_path");
    _setKeyword("third_order");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Third order DFTB requires the \"hubbard_derivs\" keyword unless the "
        "3ob slakos are used. This setup is invalid."
    );
}

#ifdef WITH_ASE
TEST_F(TestInputValidation, rejectsExplicitlyDisabledThreeObThirdOrder)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::THREEOB);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    _setKeyword("third_order");
    _setKeyword("hubbard_derivs");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "You have set custom Hubbard derivatives but disabled 3rd order DFTB. "
        "This setup is invalid."
    );
}

TEST_F(TestInputValidation, acceptsThreeObDefaultThirdOrder)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::ASE_DFTBPLUS);
    _settings.dftbSettings.setSlakosTypeByUser(SlakosType::THREEOB);
    _settings.dftbSettings.set_useThirdOrderDftbByUser(false);
    _setKeyword("hubbard_derivs");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}
#endif

TEST_F(TestInputValidation, requiresFennolModelPath)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::FENNOL);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "The FeNNol QM runner has been selected but the "
        "\"fennol_model_path\" keyword has not been set. This setup is invalid."
    );
}

TEST_F(TestInputValidation, acceptsFennolModelPath)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::FENNOL);
    _setKeyword("fennol_model_path");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, rejectsMaceModelForWrongModelType)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModelTypeByUser(MaceModelType::MACE_OFF);
    _settings.maceSettings.set_maceModelByUser(MaceModel::MEDIUM_OMAT_0);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "The 'MEDIUM_OMAT_0' model size is only compatible with the 'MACE_MP' "
        "model type."
    );
}

TEST_F(TestInputValidation, acceptsStandardMaceModelForNonMpType)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModelTypeByUser(MaceModelType::MACE_OFF);
    _settings.maceSettings.set_maceModelByUser(MaceModel::SMALL);

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, requiresPathForCustomMaceModel)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModelByUser(MaceModel::CUSTOM);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "You have requested a custom MACE model but haven't provided a MACE "
        "model path.This setup is invalid."
    );
}

TEST_F(TestInputValidation, rejectsPathForBundledMaceModel)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModelByUser(MaceModel::MEDIUM_OMAT_0);
    _setKeyword("mace_model_path");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "You have set a custom MACE model path without requesting a custom "
        "mace model size.This setup is invalid."
    );
}

TEST_F(TestInputValidation, rejectsDispersionForUltrafast)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.qmSettings.set_useDispersionCorrByUser(true);
    _settings.maceSettings.set_maceModeByUser(MaceMode::ULTRAFAST);

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "mace_mode = ultrafast does not support dispersion = on"
    );
}

TEST_F(TestInputValidation, acceptsNamedModelForUltrafast)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModeByUser(MaceMode::ULTRAFAST);

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, acceptsUltrafastWithCustomModel)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModeByUser(MaceMode::ULTRAFAST);
    _settings.maceSettings.set_maceModelByUser(MaceModel::CUSTOM);
    _setKeyword("mace_model_path");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, rejectsNeighborSkinWithoutUltrafast)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _setKeyword("mace_neighbor_skin");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "mace_neighbor_skin is only used with mace_mode = ultrafast"
    );
}

TEST_F(TestInputValidation, acceptsValidConditionalKeywords)
{
    _configureMDJob(JobType::QM_MD);
    _settings.qmSettings.set_qmMethodByUser(QMMethod::MACE);
    _settings.maceSettings.set_maceModelByUser(MaceModel::CUSTOM);
    _settings.manostatSettings.set_manostatTypeByUser(ManostatType::BERENDSEN);
    _settings.thermostatSettings.set_thermostatTypeByUser(
        ThermostatType::BERENDSEN
    );

    _setKeyword("mace_model_path");
    _setKeyword("pressure");
    _setKeyword("temp");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, requiresDecayForConstantDecayOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100U);
    _settings.optimizerSettings.set_lRStrategyByUser(
        LearningRate::CONSTANT_DECAY
    );
    _setKeyword("nstep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "The constant-decay learning rate strategy requires "
        "learning-rate-decay."
    );
}

TEST_F(TestInputValidation, acceptsExponentialDecayWithDefaultDecay)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100U);
    _settings.optimizerSettings.set_lRStrategyByUser(
        LearningRate::EXPONENTIAL_DECAY
    );
    _setKeyword("nstep");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
    EXPECT_DOUBLE_EQ(
        _settings.optimizerSettings.get_learningRateDecay(),
        defaults::LEARNING_RATE_DECAY_DEFAULT
    );
}

TEST_F(TestInputValidation, acceptsShakeInOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.constraintSettings.activateShakeByUser();
    _setKeyword("nstep");

    EXPECT_NO_THROW(_finalizeAndValidate());
}

TEST_F(TestInputValidation, acceptsMShakeInOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.constraintSettings.activateMShakeByUser();
    _setKeyword("nstep");

    EXPECT_NO_THROW(_finalizeAndValidate());
}

TEST_F(TestInputValidation, acceptsDistanceConstraintsInOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.constraintSettings.activateDistanceConstraintsByUser();
    _setKeyword("nstep");

    EXPECT_NO_THROW(_finalizeAndValidate());
}

TEST_F(TestInputValidation, acceptsShakeInMD)
{
    _configureMDJob(JobType::MM_MD);
    _settings.constraintSettings.activateShakeByUser();

    EXPECT_NO_THROW(_finalizeAndValidate());
}

TEST_F(TestInputValidation, acceptsConstantOptimizationWithoutDecay)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100U);
    _settings.optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);

    _setKeyword("nstep");

    EXPECT_NO_THROW(_reader->validateInputConfiguration(_settings));
}

TEST_F(TestInputValidation, rejectsUnimplementedLineSearchOptimization)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100U);
    _settings.optimizerSettings.set_lRStrategyByUser(
        LearningRate::LINESEARCH_WOLFE
    );
    _setKeyword("nstep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "The Wolfe line search learning rate strategy is not yet implemented"
    );
}

TEST_F(TestInputValidation, rejectsOverlappingLearningRateBounds)
{
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_OPT);
    _settings.timings.set_numberOfStepsByUser(100U);
    _settings.optimizerSettings.set_lRStrategyByUser(LearningRate::CONSTANT);
    _settings.optimizerSettings.set_minLearningRateByUser(0.5);
    _settings.optimizerSettings.set_maxLearningRateByUser(0.5);
    _setKeyword("nstep");

    ASSERT_THROW_MSG(
        _reader->validateInputConfiguration(_settings),
        exc::UserInputException,
        "The minimum learning rate 0.5 is greater or equal to the maximum "
        "learning rate 0.5, which is not allowed."
    );
}
