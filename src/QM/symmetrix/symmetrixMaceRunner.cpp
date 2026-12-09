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

#include "symmetrixMaceRunner.hpp"

#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <exception>
#include <filesystem>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "embeddedPython.hpp"
#include "exceptions.hpp"
#include "executablePath.hpp"
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "mace_foundation/evaluator.hpp"
#include "physicalData.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace QM
{
    /**
     * @brief loads a Symmetrix .json model now; any other MACE model is
     * converted on the first step, when the elements are known
     *
     * @param qmSettings The QM settings
     * @param maceSettings The MACE settings with the model and the neighbor
     * list skin
     * @param generalSettings The general settings with the floating point type
     *
     * @throw exc::QMRunnerException if Symmetrix cannot load the model
     */
    SymmetrixMaceRunner::SymmetrixMaceRunner(
        const QMSettings      &qmSettings,
        const MaceSettings    &maceSettings,
        const GeneralSettings &generalSettings
    )
        : QMRunner(qmSettings),
          _maceSettings(maceSettings),
          _generalSettings(generalSettings)
    {
        const auto &modelPath = maceSettings.get_maceModelPath();
        if (modelPath.ends_with(".json"))
        {
            _evaluator = _load(modelPath);
        }
    }

    /**
     * @brief takes an already loaded evaluator (used by the tests)
     *
     * @param qmSettings The QM settings
     * @param maceSettings The MACE settings
     * @param generalSettings The general settings
     * @param evaluator The Symmetrix evaluator
     */
    SymmetrixMaceRunner::SymmetrixMaceRunner(
        const QMSettings          &qmSettings,
        const MaceSettings        &maceSettings,
        const GeneralSettings     &generalSettings,
        std::unique_ptr<Evaluator> evaluator
    )
        : QMRunner(qmSettings),
          _maceSettings(maceSettings),
          _generalSettings(generalSettings),
          _evaluator(std::move(evaluator))
    {
    }

    SymmetrixMaceRunner::~SymmetrixMaceRunner() = default;

    /**
     * @brief evaluates energy, forces and virial of the active atoms
     *
     * @details qm_loop_time_limit is not applied: a native evaluation cannot
     * be interrupted
     *
     * @param simulationBox The simulation box
     * @param physicalData The physical data that receives energy and virial
     * @param per The periodicity of the box
     *
     * @throw exc::QMRunnerException if the evaluation fails
     */
    void SymmetrixMaceRunner::run(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        molsys::Periodicity         per,
        const FileSettings & /*fileSettings*/,
        const HybridSettings & /*hybridSettings*/
    )
    {
        _setPeriodicity(per);
        _unwrapPositions(simulationBox);

        std::vector<double> positions;
        for (const auto &position : _unwrappedPositions)
        {
            const auto value = position.numerical_value_in(angstrom);
            positions.insert(positions.end(), {value[0], value[1], value[2]});
        }

        std::vector<int> atomicNumbers;
        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            atomicNumbers.push_back(
                static_cast<int>(atom->getAtomicNumber().get())
            );
        }

        if (_evaluator == nullptr)
        {
            _evaluator = _load(_convert(atomicNumbers));
        }

        constexpr auto cellSize   = std::size_t{9};
        constexpr auto virialSize = std::size_t{6};

        // Symmetrix takes the lattice vectors as rows, PQ keeps them as columns
        const auto boxMatrix = simulationBox.getBox().getBoxMatrix();
        std::array<double, cellSize> cell{};
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                cell.at((3 * row) + column) =
                    boxMatrix[column][row].numerical_value_in(angstrom);
            }
        }

        const auto periodic = molsys::periodicAxes(per);

        std::vector<double>            forces(positions.size());
        std::array<double, virialSize> virial{};
        double                         energy = 0.0;

        try
        {
            auto _ = scopedTimer(TimerId::QMEngine, "Execute Symmetrix");

            energy = _evaluator->compute(
                static_cast<int>(atomicNumbers.size()),
                positions.data(),
                atomicNumbers.data(),
                cell.data(),
                periodic.data(),
                forces.data(),
                virial.data(),
                nullptr
            );
        }
        catch (const std::exception &error)
        {
            throw exc::QMRunnerException(
                std::format("Symmetrix evaluation failed: {}", error.what())
            );
        }

        auto offset = std::size_t{0};
        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            atom->setForce(
                {forces[offset] * eV * avogadro_constant / angstrom,
                 forces[offset + 1] * eV * avogadro_constant / angstrom,
                 forces[offset + 2] * eV * avogadro_constant / angstrom}
            );
            offset += 3;
        }

        if (_getQMSettings().get_removeNetForce())
        {
            simulationBox.removeNetForce();
        }

        physicalData.set_qmEnergy(energy * eV * avogadro_constant);

        const auto
            [virialXX, virialYY, virialZZ, virialXY, virialXZ, virialYZ] =
                virial;
        const auto virialTensor = linalg::tensor3D{
            {virialXX, virialXY, virialXZ},
            {virialXY, virialYY, virialYZ},
            {virialXZ, virialYZ, virialZZ}
        };
        const VirialPerMol virialPerMol = virialTensor * eV * avogadro_constant;

        physicalData.set_stressTensor(virialPerMol / simulationBox.getVolume());
        physicalData.addVirial(virialPerMol);
    }

    /**
     * @brief loads a Symmetrix .json model, on the GPU if PQ was built with
     * CUDA, else on the CPU
     *
     * @param modelFile The Symmetrix .json model
     * @return std::unique_ptr<Evaluator>
     *
     * @throw exc::QMRunnerException if Symmetrix cannot load the model
     */
    std::unique_ptr<Evaluator> SymmetrixMaceRunner::_load(
        const std::string &modelFile
    ) const
    {
        const auto precision =
            _generalSettings.get().getFloatingPointPybindString();
        const auto skin =
            _maceSettings.get().get_maceNeighborSkin().numerical_value_in(
                angstrom
            );

        try
        {
#ifdef WITH_SYMMETRIX_CUDA
            return mace_foundation_cuda(modelFile, precision, skin);
#else
            return mace_foundation_cpu(modelFile, precision, skin);
#endif
        }
        catch (const std::exception &error)
        {
            throw exc::QMRunnerException(
                std::format(
                    "Symmetrix could not load the MACE model: {}",
                    error.what()
                )
            );
        }
    }

    /**
     * @brief converts the MACE model for the given elements with the Python
     * packages of mace_mode = accurate, once per model, elements and
     * Symmetrix version (src/QM/scripts/symmetrix_export.py)
     *
     * @param atomicNumbers The atomic numbers of the system
     * @return std::string The converted .json model
     *
     * @throw exc::QMRunnerException if the model cannot be converted
     */
    std::string SymmetrixMaceRunner::_convert(
        const std::vector<int> &atomicNumbers
    ) const
    {
        const auto &maceSettings = _maceSettings.get();
        const auto  model = maceSettings.get_maceModel() == MaceModel::CUSTOM
                                ? maceSettings.get_maceModelPath()
                                : maceSettings.get_maceModelName();

        auto scripts = utilities::installedDataPath("scripts");
        if (!std::filesystem::is_regular_file(scripts / "symmetrix_export.py"))
        {
            scripts = _SCRIPT_PATH_;
        }

        auto elements = atomicNumbers;
        std::ranges::sort(elements);
        const auto duplicates = std::ranges::unique(elements);
        elements.erase(duplicates.begin(), duplicates.end());

        utilities::startPython();
        try
        {
            pybind11::module_::import("sys").attr("path").attr("insert")(
                0,
                scripts.string()
            );
            return pybind11::module_::import("symmetrix_export")
                .attr("export")(
                    maceSettings.get_maceModelTypeName(),
                    model,
                    elements,
                    SYMMETRIX_TAG
                )
                .cast<std::string>();
        }
        catch (const pybind11::error_already_set &error)
        {
            throw exc::QMRunnerException(
                std::format(
                    "Symmetrix could not convert the MACE model {}: {}",
                    model,
                    error.what()
                )
            );
        }
    }

    /**
     * @brief moves every active atom to its periodic image closest to the
     * position of the last call
     *
     * @details PQ wraps the atoms into the box. Without this, an atom that
     * crosses the box boundary looks to Symmetrix like a jump of one box
     * length and makes it build its neighbor list again.
     *
     * @param simulationBox The simulation box
     */
    void SymmetrixMaceRunner::_unwrapPositions(
        const molsys::SimulationBox &simulationBox
    )
    {
        if (_unwrappedPositions.size() !=
            simulationBox.getNumberOfActiveAtoms())
        {
            _unwrappedPositions.clear();
            for (const auto &atom : simulationBox.getActiveAtoms())
            {
                _unwrappedPositions.push_back(atom->getPosition());
            }
            return;
        }

        const auto &box      = simulationBox.getBox();
        auto        position = _unwrappedPositions.begin();
        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            const auto step  = atom->getPosition() - *position;
            *position       += step - box.calcShiftVector(step);
            ++position;
        }
    }
}   // namespace QM
