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

#include "orcaRunner.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <mstd/file.hpp>
#include <sstream>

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
     * @brief writes the coords file in ORCA format
     *
     * @param simulationBox
     */
    void OrcaRunner::_writeCoordsFile(
        const molsys::SimulationBox &simulationBox
    )
    {
        auto file = std::ofstream("orca_coord.xyz");
        file << simulationBox.getNumberOfActiveAtoms() << "\n\n";
        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            const auto pos = atom.get_position().numerical_value_in(angstrom);
            file << std::format(
                "{} {:.12f} {:.12f} {:.12f}\n",
                atom.get_name(),
                pos[0],
                pos[1],
                pos[2]
            );
        }
        file.close();
    }

    /**
     * @brief writes the point charge file in ORCA format
     *
     * @param simulationBox
     * @param pcFileName the name of the point charge file to be written
     */
    void OrcaRunner::_writePointChargeFile(
        const molsys::SimulationBox &simulationBox,
        const std::string           &pcFileName
    )
    {
        _usePointCharges = false;
        auto   body      = std::ostringstream();
        size_t pcCount   = 0;

        using enum molsys::HybridZone;

        for (const auto &mol : simulationBox.getInactiveMolViews())
        {
            const auto zone = mol.get_molInfo()->get_hybridZone();

            if (zone == SMOOTHING || zone == POINT_CHARGE)
            {
                for (const auto &atom : mol.get_atoms())
                {
                    const auto pos =
                        atom.get_position().numerical_value_in(angstrom);

                    body << std::format(
                        "{:.12f} {:.12f} {:.12f} {:.12f}\n",
                        atom.get_partialCharge().numerical_value_in(
                            elementary_charge
                        ),
                        pos[0],
                        pos[1],
                        pos[2]
                    );
                    ++pcCount;
                }
            }
        }

        if (pcCount == 0)
        {
            std::filesystem::remove(pcFileName);
            return;
        }

        auto pcFile = std::ofstream(pcFileName);
        pcFile << pcCount << '\n' << body.str();
        pcFile.close();
        _usePointCharges = true;
    }

    /**
     * @brief executes ORCA as the external qm program
     *
     * @param simulationBox the simulation box to apply periodic boundary
     * conditions
     * @param fileSettings the file settings containing the ORCA and point
     * charge file names
     * @param hybridSettings the hybrid settings containing the smoothing method
     */
    void OrcaRunner::execute(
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
                    "ORCA script file \"{}\" check return with status not Ok: "
                    "{}.",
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

        const auto reset           = molChangedZone || _isFirstExecution;
        const auto usePointCharges = _usePointCharges ? 1 : 0;

        const auto command = std::format(
            "{} {} {} {} {} {}",
            utilities::shellQuote(scriptFile),
            charge,
            reset ? 1 : 0,
            usePointCharges,
            utilities::shellQuote(fileSettings.get_orcaFile()),
            utilities::shellQuote(fileSettings.get_pointChargeFile())
        );
        _executeCommand(command, "ORCA");

        _isFirstExecution = false;
        _usePointCharges  = false;
    }
}   // namespace QM
