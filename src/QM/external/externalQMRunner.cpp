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

#include "externalQMRunner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <thread>

#include "externalQMRunnerDetail.hpp"
#include "hybridSettings.hpp"
#include "units/units.hpp"

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#endif

#include "box.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "globalTimer.hpp"
#include "physicalData.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"

#if !defined(_WIN32)
/**
 * @brief signal handler that records SIGINT, SIGTERM or SIGHUP while an
 * external QM program runs
 *
 * @details signal handlers need C language linkage, which is ignored for names
 * with internal linkage, so this cannot live in the unnamed namespace
 *
 * @param signalNumber received signal
 */
// NOLINTNEXTLINE(misc-use-internal-linkage): C linkage requires external
// linkage
extern "C" void pqRecordQMCancelSignal(int signalNumber)
{
    QM::detail::CancelState::flag = signalNumber;
}

namespace QM::detail
{
    /**
     * @brief installs the cancel signal handler and keeps the previous ones
     */
    ScopedCancelSignals::ScopedCancelSignals()
    {
        CancelState::flag = 0;

        struct sigaction action{};
        action.sa_handler = pqRecordQMCancelSignal;
        ::sigemptyset(&action.sa_mask);

        for (std::size_t i = 0; i < _signals.size(); ++i)
        {
            ::sigaction(_signals.at(i), &action, &_previous.at(i));

            // keep signals ignored by the caller ignored
            if (_previous.at(i).sa_handler == SIG_IGN)
            {
                ::sigaction(_signals.at(i), &_previous.at(i), nullptr);
            }
        }
    }

    /**
     * @brief restores the previous signal handlers
     */
    ScopedCancelSignals::~ScopedCancelSignals()
    {
        for (std::size_t i = 0; i < _signals.size(); ++i)
        {
            ::sigaction(_signals.at(i), &_previous.at(i), nullptr);
        }
    }

    /**
     * @brief terminates the process group of pid and reaps pid
     *
     * @details sends SIGTERM and waits until pid exits, at most
     * terminateGracePeriod; SIGKILL then stops any remaining group members.
     * pid is reaped last so its process group id cannot be reused before.
     *
     * @param pid process (group leader) to stop
     * @param status wait status of pid
     * @param pollInterval interval between checks whether pid exited
     */
    void stopProcessGroup(
        pid_t                     pid,
        int                      &status,
        std::chrono::milliseconds pollInterval
    )
    {
        constexpr auto terminateGracePeriod = std::chrono::seconds(1);

        const auto deadline =
            std::chrono::steady_clock::now() + terminateGracePeriod;

        ::killpg(pid, SIGTERM);

        siginfo_t info{};
        while (std::chrono::steady_clock::now() < deadline)
        {
            info.si_pid = 0;
            ::waitid(
                P_PID,
                static_cast<id_t>(pid),
                &info,
                WEXITED | WNOHANG | WNOWAIT
            );
            if (info.si_pid == pid)
            {
                break;
            }

            std::this_thread::sleep_for(pollInterval);
        }

        ::killpg(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
    }
}   // namespace QM::detail
#endif

namespace
{

    /**
     * @brief enumerates the types of files handled by the QM runner
     */
    enum class FileType : std::uint8_t
    {
        Force,
        Charge
    };

    /**
     * @brief throws a QMRunnerException for file errors
     *
     * @param message the error message
     * @param fileName the name of the file
     * @param qmMethod the QM method used
     * @param fileType the type of the file (force or charge)
     *
     * @throw QMRunnerException
     */
    void throwFileException(
        const std::string &message,
        const std::string &fileName,
        const std::string &qmMethod,
        FileType           fileType

    )
    {
        std::string fileTypeStr;
        switch (fileType)
        {
            case FileType::Force: fileTypeStr = "force"; break;
            case FileType::Charge: fileTypeStr = "charge"; break;
        }

        throw exc::QMRunnerException(
            std::format(
                "{} {} {} file \"{}\"",
                message,
                qmMethod,
                fileTypeStr,
                fileName
            )
        );
    }

    /**
     * @brief throws a QMRunnerException for force file errors
     *
     * @param message the error message
     * @param forceFileName the name of the force file
     * @param qmMethod the QM method used
     *
     * @throw QMRunnerException
     */
    void throwForceFileException(
        const std::string &message,
        const std::string &forceFileName,
        const std::string &qmMethod
    )
    {
        throwFileException(message, forceFileName, qmMethod, FileType::Force);
    }

    /**
     * @brief throws a QMRunnerException for charge file errors
     *
     * @param message the error message
     * @param chargeFileName the name of the charge file
     * @param qmMethod the QM method used
     *
     * @throw QMRunnerException
     */
    void throwChargeFileException(
        const std::string &message,
        const std::string &chargeFileName,
        const std::string &qmMethod
    )
    {
        throwFileException(message, chargeFileName, qmMethod, FileType::Charge);
    }

}   // namespace

namespace QM
{
    /**
     * @brief Constructs an ExternalQMRunner with the given QM settings and
     * external QM settings.
     *
     * @param qmSettings The QM settings used to configure the runner.
     * @param externalQMSettings The external QM settings used to configure the
     * runner.
     */
    ExternalQMRunner::ExternalQMRunner(
        const QMSettings         &qmSettings,
        const ExternalQMSettings &externalQMSettings
    )
        : QMRunner(qmSettings), _externalQMSettings(externalQMSettings)
    {
    }

    /**
     * @brief reads the force file (including qm energy) and sets the forces of
     * the atoms
     *
     * @param simulationBox Simulation box containing molecules and atoms.
     * @param physicalData The physical data object where the QM energy and
     * forces will be stored
     * @param qmSettings The QM settings used to configure the external QM
     * runner, which may include method-specific parameters and computational
     * options
     * @param forceFileName Path to the file containing the forces and QM
     * energy.
     *
     * @throw QMRunnerException
     *  - if the force file cannot be opened
     *  - if the force file is empty
     */
    void ExternalQMRunner::_readForceFile(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const QMSettings           &qmSettings,
        const std::string          &forceFileName
    )
    {
        std::ifstream forceFile(forceFileName);

        if (!forceFile.is_open())
        {
            const auto &qmMethod = qmSettings.get_qmMethod();
            throwForceFileException(
                "Cannot open",
                forceFileName,
                QMMethodMeta::toString(qmMethod)
            );
        }

        if (forceFile.peek() == std::ifstream::traits_type::eof())
        {
            throwForceFileException(
                "Empty",
                forceFileName,
                QMMethodMeta::toString(qmSettings.get_qmMethod())
            );
        }

        double energy = 0.0;

        if (!(forceFile >> energy))
        {
            throwForceFileException(
                "Cannot read QM energy from",
                forceFileName,
                QMMethodMeta::toString(qmSettings.get_qmMethod())
            );
        }

        if (!std::isfinite(energy))
        {
            throwForceFileException(
                "Invalid QM energy (NaN/Inf) in",
                forceFileName,
                QMMethodMeta::toString(qmSettings.get_qmMethod())
            );
        }

        physicalData.set_qmEnergy(energy * hartree * avogadro_constant);

        auto readForces = [&forceFile, &forceFileName, &qmSettings](auto &atom)
        {
            auto grad = linalg::Vec3D();

            if (!(forceFile >> grad[0] >> grad[1] >> grad[2]))
            {
                throwForceFileException(
                    "Incomplete",
                    forceFileName,
                    QMMethodMeta::toString(qmSettings.get_qmMethod())
                );
            }

            for (size_t i = 0; i < 3; ++i)
            {
                if (!std::isfinite(grad[i]))
                {
                    throwForceFileException(
                        "Invalid QM force component (NaN/Inf) in",
                        forceFileName,
                        QMMethodMeta::toString(qmSettings.get_qmMethod())
                    );
                }
            }

            atom.set_force(-grad * hartree / bohr * avogadro_constant);
        };

        std::ranges::for_each(simulationBox.getActiveAtoms(), readForces);

        forceFile.close();

        if (qmSettings.get_removeNetForce())
            simulationBox.removeNetForce();
    }

    /**
     * @brief reads the charge file (qm_charges) and sets the _qmCharge of the
     * atoms
     *
     * @param simulationBox Simulation box containing molecules and atoms.
     * @param qmSettings The QM settings used to configure the external QM
     * runner, which may include method-specific parameters and computational
     * options
     * @param chargeFileName Path to the file containing the QM charges.
     *
     * @throw QMRunnerException
     *  - if the charge file cannot be opened
     *  - if the charge file is empty
     */
    void ExternalQMRunner::_readChargeFile(
        molsys::SimulationBox &simulationBox,
        const QMSettings      &qmSettings,
        const std::string     &chargeFileName
    )
    {
        std::ifstream chargeFile(chargeFileName);

        if (!chargeFile.is_open())
        {
            throwChargeFileException(
                "Cannot open",
                chargeFileName,
                QMMethodMeta::toString(qmSettings.get_qmMethod())
            );
        }

        if (chargeFile.peek() == std::ifstream::traits_type::eof())
        {
            throwChargeFileException(
                "Empty",
                chargeFileName,
                QMMethodMeta::toString(qmSettings.get_qmMethod())
            );
        }

        simulationBox.resetQMCharges();

        auto readCharges =
            [&chargeFile, &chargeFileName, &qmSettings](auto &atom)
        {
            auto charge = 0.0;

            if (!(chargeFile >> charge))
            {
                throwChargeFileException(
                    "Incomplete",
                    chargeFileName,
                    QMMethodMeta::toString(qmSettings.get_qmMethod())
                );
            }
            if (!std::isfinite(charge))
            {
                throwChargeFileException(
                    "Invalid value in",
                    chargeFileName,
                    QMMethodMeta::toString(qmSettings.get_qmMethod())
                );
            }

            atom.set_qmCharge(charge * elementary_charge);
        };

        std::ranges::for_each(simulationBox.getActiveAtoms(), readCharges);

        chargeFile.close();
    }

    /**
     * @brief run the qm engine
     *
     * @param simulationBox SimulationBox reference
     * @param physicalData PhysicalData reference
     * @param per periodicity of the system
     * @param fileSettings Object containing file paths and settings required
     * for the execution of the external QM program.
     * @param hybridSettings The hybrid settings of the system, which may
     * influence the execution of the QM engine, particularly in the context of
     * hybrid QM/MM simulations.
     *
     */
    void ExternalQMRunner::run(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        molsys::Periodicity         per,
        const FileSettings         &fileSettings,
        const HybridSettings       &hybridSettings
    )
    {
        if (per != molsys::Periodicity::XYZ &&
            per != molsys::Periodicity::NON_PERIODIC)
        {
            throw exc::QMRunnerException(
                "External QM runners only available for non- and 3D-periodic "
                "calculations."
            );
        }

        _setPeriodicity(per);

        {
            auto _ = scopedTimer(TimerId::QMEngine, "Write Coordinates");
            _writeCoordsFile(simulationBox);
        }

        if (hybridSettings.isActive())
        {
            auto _ = scopedTimer(TimerId::QMEngine, "Write Pointcharges");
            _writePointChargeFile(
                simulationBox,
                fileSettings.get_pointChargeFile()
            );
        }

        const auto resultFiles = std::array{
            fileSettings.get_qmForcesTempFile(),
            fileSettings.get_qmChargesTempFile(),
            fileSettings.get_stressTensorTempFile()
        };
        for (const auto &file : resultFiles) std::filesystem::remove(file);

        {
            auto _ =
                scopedTimer(TimerId::QMEngine, "Execute External QM Runner");
            execute(simulationBox, fileSettings, hybridSettings);
        }

        {
            auto _ = scopedTimer(TimerId::QMEngine, "Read Forces");
            _readForceFile(
                simulationBox,
                physicalData,
                _getQMSettings(),
                fileSettings.get_qmForcesTempFile()
            );
        }

        {
            auto _ = scopedTimer(TimerId::QMEngine, "Read Charges");
            _readChargeFile(
                simulationBox,
                _getQMSettings(),
                fileSettings.get_qmChargesTempFile()
            );
        }

        if (per != molsys::Periodicity::NON_PERIODIC)
        {
            auto _ = scopedTimer(TimerId::QMEngine, "Read Stress Tensor");
            _readStressTensor(
                *simulationBox.get_box(),
                physicalData,
                fileSettings.get_stressTensorTempFile()
            );
        }
    }

    void ExternalQMRunner::_executeCommand(
        std::string_view command,
        std::string_view program
    ) const
    {
#if defined(_WIN32)
        static_cast<void>(command);
        throw QMRunnerException(
            std::format(
                "{} command execution is not supported on Windows",
                program
            )
        );
#else
        constexpr auto execFailedStatus = 127;
        constexpr auto pollInterval     = std::chrono::milliseconds(10);

        auto       shell         = std::string("sh");
        auto       shellFlag     = std::string("-c");
        auto       commandString = std::string(command);
        const auto timeLimit     = _getQMSettings().get_qmLoopTimeLimit();

        const pid_t pid = ::fork();
        if (pid < 0)
            throw exc::QMRunnerException(
                std::format("{} command could not be started", program)
            );

        if (pid == 0)
        {
            ::setpgid(0, 0);
            auto argv = std::array<char *, 4>{
                shell.data(),
                shellFlag.data(),
                commandString.data(),
                nullptr
            };
            ::execv("/bin/sh", argv.data());
            ::_exit(execFailedStatus);
        }

        ::setpgid(pid, pid);

        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::duration<double>(timeLimit.numerical_value_in(s));

        int status = 0;
        {
            const auto cancelSignals = detail::ScopedCancelSignals{};

            while (true)
            {
                const auto result = ::waitpid(pid, &status, WNOHANG);

                if (result == pid)
                    break;

                if (result < 0 && errno != EINTR)
                    throw exc::QMRunnerException(
                        std::format("{} command could not be awaited", program)
                    );

                if (detail::CancelState::flag != 0)
                {
                    detail::stopProcessGroup(pid, status, pollInterval);
                    break;
                }

                if (timeLimit > 0.0 &&
                    std::chrono::steady_clock::now() >= deadline)
                {
                    detail::stopProcessGroup(pid, status, pollInterval);
                    throw exc::QMRunnerException("QM calculation timeout");
                }

                std::this_thread::sleep_for(pollInterval);
            }
        }

        // previous handlers are restored; deliver the signal to PQ itself
        if (detail::CancelState::flag != 0)
        {
            static_cast<void>(::raise(detail::CancelState::flag));
        }

        if (!WIFEXITED(status) || WEXITSTATUS(status) != EXIT_SUCCESS)
            throw exc::QMRunnerException(
                std::format("{} command failed with status {}", program, status)
            );
#endif
    }

    /**
     * @brief writes the point charge file; no point charges by default
     */
    void ExternalQMRunner::_writePointChargeFile(
        const molsys::SimulationBox & /*simulationBox*/,
        const std::string & /*pointChargeFileName*/
    )
    {
    }

    /**
     * @brief reads the stress tensor of a runner with stress and adds it and
     * its virial to the physical data
     *
     * @details the file holds the 3x3 tensor -dE/de / V in Hartree/Bohr^3,
     * row by row; runners without stress read nothing
     *
     * @param box simulation box, its volume gives the virial
     * @param physicalData Physical data object to which the stress tensor and
     * virial will be added.
     * @param stressFileName Path to the file containing the stress tensor.
     * @throws exc::QMRunnerException if the stress tensor file cannot be
     * opened, if it is incomplete, or if it contains invalid values.
     */
    void ExternalQMRunner::_readStressTensor(
        const molsys::Box          &box,
        physicalData::PhysicalData &physicalData,
        const std::string          &stressFileName
    )
    {
        if (!hasStress())
        {
            return;
        }

        std::ifstream stressFile(stressFileName);

        if (!stressFile.is_open())
        {
            throw exc::QMRunnerException(
                std::format(
                    "Cannot open {} stress tensor \"{}\"",
                    QMMethodMeta::toString(_getQMSettings().get_qmMethod()),
                    stressFileName
                )
            );
        }

        linalg::StaticMatrix3x3<double> stress{0.0};

        if (!(stressFile >> stress[0][0] >> stress[0][1] >> stress[0][2] >>
              stress[1][0] >> stress[1][1] >> stress[1][2] >> stress[2][0] >>
              stress[2][1] >> stress[2][2]))
        {
            throw exc::QMRunnerException(
                std::format(
                    "Incomplete {} stress tensor \"{}\"",
                    QMMethodMeta::toString(_getQMSettings().get_qmMethod()),
                    stressFileName
                )
            );
        }

        for (size_t row = 0; row < 3; ++row)
        {
            for (size_t column = 0; column < 3; ++column)
            {
                if (!std::isfinite(stress[row][column]))
                {
                    throw exc::QMRunnerException(
                        std::format(
                            "Invalid value in {} stress tensor \"{}\"",
                            QMMethodMeta::toString(
                                _getQMSettings().get_qmMethod()
                            ),
                            stressFileName
                        )
                    );
                }
            }
        }

        const Stress stress_ = stress * hartree / bohr3 * avogadro_constant;
        const auto   virial  = stress_ * box.getVolume();

        physicalData.set_stressTensor(stress_);
        physicalData.addVirial(virial);

        stressFile.close();
    }

    /**
     * @brief whether the runner adds the QM stress tensor and virial
     *
     * @return false, the external programs run without a cell by default
     */
    bool ExternalQMRunner::hasStress() const { return false; }

    /********************************
     *                              *
     * standard getters and setters *
     *                              *
     ********************************/

    /**
     * @brief getter for the external QM settings
     *
     * @return const ExternalQMSettings&
     */
    const ExternalQMSettings &ExternalQMRunner::_getExternalQMSettings() const
    {
        return _externalQMSettings.get();
    }

}   // namespace QM
