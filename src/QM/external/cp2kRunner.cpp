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

#include "cp2kRunner.hpp"

#include <format>
#include <fstream>
#include <mstd/file.hpp>
#include <mstd/file/file.hpp>

#include "box.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "hybridSettings.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace QM
{
    /**
     * @brief writes the geometry for the CP2K driver as an extended xyz file
     *
     * @details The comment line carries the lattice vectors (in Angstrom) of
     * periodic systems as Lattice="ax ay az bx by bz cx cy cz"; for
     * non-periodic systems it is empty.
     *
     * @param simulationBox
     *
     * @throws exc::InputFileException if the file cannot be written
     */
    void Cp2kRunner::_writeCoordsFile(
        const molsys::SimulationBox &simulationBox
    )
    {
        auto file = std::ofstream("cp2k_coord.xyz");
        file << simulationBox.getNumberOfActiveAtoms() << '\n';

        if (_getPeriodicity() == molsys::Periodicity::NON_PERIODIC)
        {
            file << '\n';
        }
        else
        {
            const auto matrix =
                simulationBox.get_box()->getBoxMatrix(_getPeriodicity());

            file << "Lattice=\"";
            for (size_t vector = 0; vector < 3; ++vector)
            {
                for (size_t component = 0; component < 3; ++component)
                {
                    file << std::format(
                        "{:.12f}{}",
                        matrix[component][vector].numerical_value_in(angstrom),
                        (vector == 2 && component == 2) ? "" : " "
                    );
                }
            }
            file << "\" pbc=\"T T T\"\n";
        }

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

        // a stale file that cannot be overwritten would make CP2K run on the
        // geometry of an earlier step
        if (!file)
        {
            throw exc::InputFileException(
                "Cannot write the CP2K coordinate file \"cp2k_coord.xyz\"."
            );
        }
    }

    /**
     * @brief executes the CP2K driver script
     *
     * @param simulationBox the simulation box providing the QM charge
     * @param fileSettings the file settings containing the CP2K template name
     * @param hybridSettings the hybrid settings (unused, point charges are not
     * supported)
     *
     * @throws exc::InputFileException if the script does not exist
     */
    void Cp2kRunner::execute(
        const molsys::SimulationBox &simulationBox,
        const FileSettings          &fileSettings,
        const HybridSettings & /*hybridSettings*/
    )
    {
        const auto scriptFile = _getExternalQMSettings().get_qmScript();

        const auto fileStatus = mstd::RegularFile(scriptFile).status();
        if (fileStatus != mstd::FileStatus::Ok)
        {
            throw exc::InputFileException(
                std::format(
                    "CP2K script file \"{}\" check return with status not "
                    "Ok: {}.",
                    scriptFile,
                    mstd::FileStatusMeta::toString(fileStatus)
                )
            );
        }

        // The driver ignores the orbital reset flag (CP2K restarts from its
        // own wavefunction file) and has no point charges: "0 0".
        const auto command = std::format(
            "{} {} 0 0 {} {}",
            utilities::shellQuote(scriptFile),
            simulationBox.calcActiveMolCharge(),
            utilities::shellQuote(fileSettings.get_cp2kFile()),
            utilities::shellQuote(fileSettings.get_pointChargeFile())
        );
        _executeCommand(command, "CP2K");
    }

    /**
     * @brief reads the stress tensor written by the CP2K driver
     *
     * @param box the box of the system
     * @param physicalData the physical data receiving stress tensor and virial
     * @param stressFileName the stress tensor file
     */
    void Cp2kRunner::_readStressTensor(
        const molsys::Box          &box,
        physicalData::PhysicalData &physicalData,
        const std::string          &stressFileName
    )
    {
        _readStressTensorFile(box, physicalData, stressFileName);
    }
}   // namespace QM
