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

#include "aseQMRunner.hpp"

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "aseQMRunnerDetail.hpp"
#include "units/units.hpp"

#if !defined(_WIN32)
#include <pthread.h>
#endif

#include "box.hpp"
#include "embeddedPython.hpp"
#include "exceptions.hpp"
#include "globalTimer.hpp"
#include "interrupt.hpp"
#include "physicalData.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"

namespace QM
{

    namespace detail
    {
        /**
         * @brief get the positions of the atoms in the ASE Atoms object
         *
         * @param simulationBox the simulation box to apply periodic boundary
         * conditions
         *
         * @return py::array
         *
         * @throw py::error_already_set if the construction of the array fails
         */
        pybind11::array asePositions(const molsys::SimulationBox &simulationBox)
        {
            const auto nAtoms = simulationBox.getNumberOfActiveAtoms();
            const auto pos =
                simulationBox.getFlattenedActiveAtomPositionsInAngstrom();

            const auto shape      = std::vector<size_t>{nAtoms, 3};
            const auto sizeDouble = sizeof(double);
            const auto strides =
                std::vector<size_t>{sizeDouble * 3, sizeDouble};

            try
            {
                auto positions_array = pybind11::array_t<double>(
                    static_cast<ssize_t>(nAtoms) * 3,
                    pos.data()
                );

                const auto positions_array_reshaped = pybind11::array(
                    pybind11::buffer_info(
                        positions_array.mutable_data(),   // Pointer to data
                        sizeDouble,                       // Size of one scalar
                        pybind11::format_descriptor<double>::format(
                        ),        // Data type
                        2,        // Number of dimensions
                        shape,    // Shape (N, 3)
                        strides   // Strides
                    )
                );

                return positions_array_reshaped;
            }
            catch (const pybind11::error_already_set &)
            {
                ::PyErr_Print();
                throw;
            }
        }

        /**
         * @brief get the cell of the ASE Atoms object
         *
         * @param simulationBox the simulation box to apply periodic boundary
         * conditions
         *
         * @return pybind11::array_t<double>
         *
         * @throw pybind11::error_already_set if the construction of the array
         * fails
         */
        pybind11::array_t<double> aseCell(
            const molsys::SimulationBox &simulationBox
        )
        {
            const auto &boxDimension = simulationBox.getBoxDimensions();
            const auto &boxAngles    = simulationBox.getBoxAngles();

            constexpr auto                   boxArraySize = 6;
            std::array<double, boxArraySize> box_array    = {
                boxDimension[0].numerical_value_in(angstrom),
                boxDimension[1].numerical_value_in(angstrom),
                boxDimension[2].numerical_value_in(angstrom),
                boxAngles[0].numerical_value_in(deg),
                boxAngles[1].numerical_value_in(deg),
                boxAngles[2].numerical_value_in(deg)
            };

            try
            {
                const auto box_array_ =
                    pybind11::array_t<double>(6, box_array.data());

                return box_array_;
            }
            catch (const pybind11::error_already_set &)
            {
                ::PyErr_Print();
                throw;
            }
        }

        /**
         * @brief get the periodic boundary conditions of the ASE Atoms object
         *
         * @param periodicity the periodicity of the simulation box
         *
         * @return pybind11::array_t<bool>
         *
         * @throw pybind11::error_already_set if the construction of the array
         * fails
         */
        pybind11::array_t<bool> asePBC(molsys::Periodicity periodicity)
        {
            std::array<bool, 3> pbc_array{true, true, true};

            using enum molsys::Periodicity;
            switch (periodicity)
            {
                case NON_PERIODIC: pbc_array = {false, false, false}; break;
                case X: pbc_array = {true, false, false}; break;
                case Y: pbc_array = {false, true, false}; break;
                case Z: pbc_array = {false, false, true}; break;
                case XY: pbc_array = {true, true, false}; break;
                case XZ: pbc_array = {true, false, true}; break;
                case YZ: pbc_array = {false, true, true}; break;
                case XYZ: pbc_array = {true, true, true}; break;
            }

            try
            {
                return pybind11::array_t<bool>(3, pbc_array.data());
            }
            catch (const pybind11::error_already_set &)
            {
                ::PyErr_Print();
                throw;
            }
        }

        /**
         * @brief get the atomic numbers of the atoms in the ASE Atoms object
         *
         * @param simulationBox the simulation box to apply periodic boundary
         * conditions
         *
         * @return pybind11::array_t<int>
         *
         * @throw pybind11::error_already_set if the construction of the array
         * fails
         */
        pybind11::array_t<int> aseAtomicNumbers(
            const molsys::SimulationBox &simulationBox
        )
        {
            const auto atomicNumbers = simulationBox.getAtomicNumbers();
            const auto nAtoms        = simulationBox.getNumberOfAtoms();

            std::vector<int> atomicNumbersInt;
            atomicNumbersInt.reserve(nAtoms);

            for (const auto &atomicNumber : atomicNumbers)
                atomicNumbersInt.push_back(
                    static_cast<int>(atomicNumber.get())
                );

            try
            {
                const auto atomicNumbers_ = pybind11::array_t<int>(
                    static_cast<ssize_t>(nAtoms),
                    atomicNumbersInt.data()
                );

                return atomicNumbers_;
            }
            catch (const pybind11::error_already_set &)
            {
                ::PyErr_Print();
                throw;
            }
        }

        /**
         * @brief the thread that calls this function
         *
         * @return PythonThread
         */
#if !defined(_WIN32)
        PythonThread currentThread() { return ::pthread_self(); }
#else
        PythonThread currentThread() { return 0; }
#endif

        /**
         * @brief interrupts the running Python code once qm_loop_time_limit
         * is exceeded
         *
         * @details an exception thrown in this thread would terminate PQ, so
         * the Python call in the calling thread is interrupted instead
         * (KeyboardInterrupt) and timedOut is set. If SIGINT is handled,
         * the signal is also sent to the calling thread to wake up blocking
         * calls such as time.sleep or subprocess waits.
         *
         * @param stopToken stops the watchdog when the QM step is done
         * @param timedOut set to true if the time limit was exceeded
         * @param pythonThread thread that runs the Python calculation
         * @param qmLoopTimeLimit time limit of one QM step
         */
        void interruptAfterTimeout(
            const std::stop_token &stopToken,
            std::atomic_bool      &timedOut,
            PythonThread           pythonThread,
            const TimeMs          &qmLoopTimeLimit
        )
        {
            constexpr auto pollInterval = std::chrono::milliseconds(10);

            if (qmLoopTimeLimit <= TimeMs::zero())
            {
                return;
            }

            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::duration<double>(
                                      qmLoopTimeLimit.numerical_value_in(s)
                                  );

            while (std::chrono::steady_clock::now() < deadline)
            {
                if (stopToken.stop_requested())
                {
                    return;
                }

                std::this_thread::sleep_for(pollInterval);
            }

            timedOut = true;
            ::PyErr_SetInterrupt();

#if !defined(_WIN32)
            utilities::wakePythonThread(pythonThread);
#else
            static_cast<void>(pythonThread);
#endif
        }

    }   // namespace detail

    /**
     * @class AseQMRunner::AseInterface
     *
     * @brief PIMPL Interface to the ASE QM calculator
     */
    struct __attribute__((visibility("default"))) AseQMRunner::AseInterface
    {
        pybind11::object calculator;
        pybind11::object atomsModule;
        pybind11::object atoms;

        pybind11::array_t<double> forces;
        pybind11::array_t<double> stress;
    };

    /**
     * @brief Construct a new AseQMRunner::AseQMRunner object
     *
     * @throw pybind11::error_already_set if the import of the ase.atoms module
     * fails
     * @throw std::runtime_error if Python cannot be started
     */
    AseQMRunner::AseQMRunner(const QMSettings &settings)
        : QMRunner(settings),
          // AseInterface holds numpy objects, so Python must run first
          _ase(
              []
              {
                  utilities::startPython();
                  return std::make_unique<AseInterface>();
              }()
          )
    {
        try
        {
            const auto warningsModule = pybind11::module_::import("warnings");
            warningsModule.attr("filterwarnings")("ignore");

            const auto ioModule      = pybind11::module_::import("io");
            const auto sysModule     = pybind11::module_::import("sys");
            auto       old_stdout    = sysModule.attr("stdout");
            const auto mystdout      = ioModule.attr("StringIO")();
            sysModule.attr("stdout") = mystdout;

            _ase->atomsModule = pybind11::module_::import("ase.atoms");

            sysModule.attr("stdout") = old_stdout;
        }
        catch (const pybind11::error_already_set &)
        {
            ::PyErr_Print();
            throw;
        }
    }

    AseQMRunner::~AseQMRunner() = default;

    /**
     * @brief run the ASE QM calculation
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param physicalData
     * @param per the periodicity to apply to the simulation box
     *
     * @throw QMRunnerException if the calculation exceeds qm_loop_time_limit
     */
    void AseQMRunner::run(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        molsys::Periodicity         per,
        const FileSettings & /*fileSettings*/,
        const HybridSettings & /*hybridSettings*/
    )
    {
        _setPeriodicity(per);

        auto         timedOut = std::atomic_bool{false};
        std::jthread timeoutThread{[&timedOut,
                                    pythonThread = detail::currentThread(),
                                    this](const std::stop_token &stopToken)
                                   {
                                       detail::interruptAfterTimeout(
                                           stopToken,
                                           timedOut,
                                           pythonThread,
                                           _getQMSettings().get_qmLoopTimeLimit(
                                           )
                                       );
                                   }};

        try
        {
            {
                auto _ = scopedTimer(TimerId::QMEngine, "Build ASE Atoms");
                buildAseAtoms(simulationBox);
            }

            {
                auto _ = scopedTimer(TimerId::QMEngine, "Execute ASE QM");
                execute();
            }

            {
                auto _ = scopedTimer(TimerId::QMEngine, "Collect ASE Data");
                collectData(simulationBox, physicalData);
            }
        }
        catch (const pybind11::error_already_set &error)
        {
            timeoutThread.request_stop();
            timeoutThread.join();

            if (timedOut && error.matches(PyExc_KeyboardInterrupt))
            {
                throw exc::QMRunnerException("QM calculation timeout");
            }

            throw;
        }

        timeoutThread.request_stop();
        timeoutThread.join();

        // the limit was hit right after Python returned: drop the pending
        // interrupt so it does not abort the next Python call
        if (timedOut && ::PyErr_CheckSignals() != 0)
        {
            ::PyErr_Clear();
        }
    }

    /**
     * @brief execute the ASE QM calculation
     *
     * @throw pybind11::error_already_set if the execution of the ASE QM
     * calculation fails
     */
    void AseQMRunner::execute()
    {
        try
        {
            _ase->atoms.attr("set_calculator")(_ase->calculator);

            const auto forces = _ase->atoms.attr("get_forces")();
            const auto energy = _ase->atoms.attr("get_potential_energy")();
            const auto stress =
                _ase->atoms.attr("get_stress")(pybind11::arg("voigt") = false);

            _ase->forces = forces.cast<pybind11::array_t<double>>();
            _energy      = energy.cast<double>() * eV;
            _ase->stress = stress.cast<pybind11::array_t<double>>();
        }
        catch (const pybind11::error_already_set &)
        {
            ::PyErr_Print();
            throw;
        }
    }

    /**
     * @brief collect the data from the ASE QM calculation
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param physicalData
     */
    void AseQMRunner::collectData(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData
    ) const
    {
        collectForces(simulationBox);
        collectEnergy(physicalData);
        collectStress(simulationBox, physicalData);
    }

    /**
     * @brief collect the forces from the ASE QM calculation
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     *
     * @throw pybind11::error_already_set if the collection of the forces fails
     */
    void AseQMRunner::collectForces(molsys::SimulationBox &simulationBox) const
    {
        const auto nAtoms = simulationBox.getNumberOfAtoms();

        try
        {
            const auto forces = _ase->forces.unchecked<2>();

            for (size_t i = 0; i < nAtoms; ++i)
            {
                simulationBox.get_atoms()[i]->set_force(
                    {forces(i, 0) * eV * avogadro_constant / angstrom,
                     forces(i, 1) * eV * avogadro_constant / angstrom,
                     forces(i, 2) * eV * avogadro_constant / angstrom}
                );
            }
        }
        catch (const pybind11::error_already_set &)
        {
            ::PyErr_Print();
            throw;
        }

        if (_getQMSettings().get_removeNetForce())
            simulationBox.removeNetForce();
    }

    /**
     * @brief collect the energy from the ASE QM calculation
     *
     * @param physicalData
     */
    void AseQMRunner::collectEnergy(
        physicalData::PhysicalData &physicalData
    ) const
    {
        physicalData.set_qmEnergy(_energy * avogadro_constant);
    }

    /**
     * @brief collect the stress from the ASE QM calculation
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param physicalData
     *
     * @throw pybind11::error_already_set if the collection of the stress fails
     */
    void AseQMRunner::collectStress(
        const molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData  &physicalData
    ) const
    {
        linalg::tensor3D stress_;

        try
        {
            const auto stress = _ase->stress.unchecked<2>();

            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j) stress_[i][j] = -stress(i, j);
        }
        catch (const pybind11::error_already_set &)
        {
            ::PyErr_Print();
            throw;
        }

        const Stress stress = stress_ * eV * avogadro_constant / angstrom3;

        const auto virial = stress * simulationBox.getVolume();

        physicalData.set_stressTensor(stress);
        physicalData.addVirial(virial);
    }

    /**
     * @brief build the ASE Atoms object
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     *
     * @throw pybind11::error_already_set if the construction of the Atoms
     * object fails
     */
    void AseQMRunner::buildAseAtoms(const molsys::SimulationBox &simulationBox)
    {
        try
        {
            const auto positions     = detail::asePositions(simulationBox);
            const auto cell          = detail::aseCell(simulationBox);
            const auto pbc           = detail::asePBC(_getPeriodicity());
            const auto atomicNumbers = detail::aseAtomicNumbers(simulationBox);

            _ase->atoms = _ase->atomsModule.attr("Atoms")(
                pybind11::arg("positions") = positions,
                pybind11::arg("numbers")   = atomicNumbers,
                pybind11::arg("cell")      = cell,
                pybind11::arg("pbc")       = pbc
            );
        }
        catch (const pybind11::error_already_set &)
        {
            ::PyErr_Print();
            throw;
        }
    }

    /**
     * @brief set the ASE calculator
     *
     * @param calculator
     */
    void AseQMRunner::_setAseCalculator(const pybind11::object &calculator)
    {
        _ase->calculator = calculator;
    }

}   // namespace QM
