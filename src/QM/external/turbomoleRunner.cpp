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

#include "turbomoleRunner.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <mstd/file.hpp>
#include <string>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "hybridConfigurator.hpp"
#include "hybridSettings.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace QM
{

    /**
     * @brief writes the coords file in turbomole format
     *
     * @param simulationBox
     */
    void TurbomoleRunner::_writeCoordsFile(
        const molsys::SimulationBox &simulationBox
    )
    {
        const std::string fileName = "coord";
        std::ofstream     coordsFile(fileName);

        coordsFile << "$coord\n";

        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            const auto pos = atom.get_position().numerical_value_in(bohr);

            coordsFile << std::format(
                "   {:16.12f}   {:16.12f}   {:16.12f}   {}\n",
                pos[0],
                pos[1],
                pos[2],
                atom.get_name()
            );
        }

        coordsFile << "$end\n";

        coordsFile.close();
    }

    /**
     * @brief writes the point charge file in turbomole format
     *
     * @param simulationBox
     * @param pointChargeFileName Path to the file where point charges will be
     * written.
     *
     * @throws exc::QMRunnerException if the point charges file cannot be
     * opened, written to, or if it contains invalid values.
     */
    void TurbomoleRunner::_writePointChargeFile(
        const molsys::SimulationBox &simulationBox,
        const std::string           &pointChargeFileName
    )
    {
        std::ofstream pcFile(pointChargeFileName);

        using enum molsys::HybridZone;

        for (const auto &mol : simulationBox.getInactiveMolViews())
        {
            const auto zone = mol.get_molInfo()->get_hybridZone();

            if (zone == SMOOTHING || zone == POINT_CHARGE)
            {
                for (const auto &atom : mol.get_atoms())
                {
                    const auto pos =
                        atom.get_position().numerical_value_in(bohr);
                    pcFile << std::format(
                        "{:16.12f}\t{:16.12f}\t{:16.12f}\t{:16.12f}\n",
                        pos[0],
                        pos[1],
                        pos[2],
                        atom.get_partialCharge().numerical_value_in(
                            elementary_charge
                        )
                    );
                    _usePointCharges = true;
                }
            }
        }
        pcFile.close();

        if (!_usePointCharges)
            std::filesystem::remove(pointChargeFileName);
    }

    /**
     * @brief executes the external qm program
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param fileSettings Object containing file paths and settings required
     * for the execution of the external QM program.
     * @param hybridSettings The hybrid settings of the system, which may
     * influence the execution of the QM script, particularly in the context of
     * hybrid QM/MM simulations.
     *
     * @throws exc::QMRunnerException if the external QM program cannot be
     * executed successfully, or if required input files are missing or
     * invalid.
     *
     */
    void TurbomoleRunner::execute(
        const molsys::SimulationBox &simulationBox,
        const FileSettings          &fileSettings,
        const HybridSettings        &hybridSettings
    )
    {
        using enum SmoothingMethod;

        const auto scriptFile = _getExternalQMSettings().get_qmScript();

        const auto fileStatus = mstd::RegularFile(scriptFile).status();
        if (fileStatus != mstd::FileStatus::Ok)
        {
            throw exc::InputFileException(
                std::format(
                    "Turbomole script file \"{}\" check return with status not "
                    "Ok: {}.",
                    scriptFile,
                    mstd::FileStatusMeta::toString(fileStatus)
                )
            );
        }

        auto charge = simulationBox.calcActiveMolCharge();
        auto molChangedZone =
            configurator::HybridConfigurator::getMoleculeChangedZone();

        // TODO(ape): https://github.com/MolarVerse/PQ/issues/200
        if (hybridSettings.get_smoothing() == EXACT)
            molChangedZone = true;

        const auto runTMDefine = molChangedZone || _isFirstExecution ? 1 : 0;
        const auto usePointCharges = _usePointCharges ? 1 : 0;

        const auto command = std::format(
            "{} {} {} {} {} {}",
            utilities::shellQuote(scriptFile),
            charge,
            runTMDefine,
            usePointCharges,
            utilities::shellQuote(fileSettings.get_tmFile()),
            utilities::shellQuote(fileSettings.get_pointChargeFile())
        );
        _executeCommand(command, "Turbomole");

        _isFirstExecution = false;
        _usePointCharges  = false;
    }

}   // namespace QM
