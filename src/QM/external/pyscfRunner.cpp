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

#include "pyscfRunner.hpp"

#include <cstddef>
#include <format>
#include <fstream>
#include <mstd/file.hpp>
#include <mstd/file/file.hpp>
#include <string>

#include "box.hpp"
#include "exceptions.hpp"
#include "qmSettings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace QM
{

    /**
     * @brief writes the coords file in order to run the external qm program
     *
     * @details with stress the comment line holds the cell vectors in
     * angstrom, one after the other, as Lattice="a_x a_y a_z b_x ... c_z"
     *
     * @param simulationBox Simulation box containing molecules and atoms.
     */
    void PySCFRunner::_writeCoordsFile(
        const molsys::SimulationBox &simulationBox
    )
    {
        const std::string fileName = "coords.xyz";
        std::ofstream     coordsFile(fileName);

        coordsFile << simulationBox.getNumberOfActiveAtoms() << '\n';

        if (hasStress() &&
            _getPeriodicity() != molsys::Periodicity::NON_PERIODIC)
        {
            const auto boxMatrix =
                simulationBox.get_box()->getBoxMatrix(_getPeriodicity());

            const auto cell = [&boxMatrix](size_t row, size_t column)
            { return boxMatrix[row][column].numerical_value_in(angstrom); };

            coordsFile << std::format(
                "Lattice=\"{:.12f} {:.12f} {:.12f} {:.12f} {:.12f} {:.12f} "
                "{:.12f} {:.12f} {:.12f}\"",
                cell(0, 0),
                cell(1, 0),
                cell(2, 0),
                cell(0, 1),
                cell(1, 1),
                cell(2, 1),
                cell(0, 2),
                cell(1, 2),
                cell(2, 2)
            );
        }

        coordsFile << '\n';

        for (const auto &atom : simulationBox.getActiveAtoms())
        {
            coordsFile << std::format(
                "{:5s}\t{:16.12f}\t{:16.12f}\t{:16.12f}\n",
                atom.get_name(),
                atom.get_position().numerical_value_in(angstrom)[0],
                atom.get_position().numerical_value_in(angstrom)[1],
                atom.get_position().numerical_value_in(angstrom)[2]
            );
        }

        coordsFile.close();
    }

    /**
     * @brief whether the runner adds the QM stress tensor and virial
     *
     * @return true if PySCF runs with the cell (pyscf_periodic = true)
     */
    bool PySCFRunner::hasStress() const
    {
        return _getExternalQMSettings().get_pyscfPeriodic();
    }

    /**
     * @brief executes the qm script of the external program
     *
     */
    void PySCFRunner::execute(
        const molsys::SimulationBox & /*simBox*/,
        const FileSettings & /*fileSettings*/
        ,
        const HybridSettings & /*hybridSettings*/
    )
    {
        const auto scriptFileName = _getExternalQMSettings().get_qmScript();

        const auto fileStatus = mstd::RegularFile(scriptFileName).status();
        if (fileStatus != mstd::FileStatus::Ok)
        {
            throw exc::InputFileException(
                std::format(
                    "PySCF script file \"{}\" check return with status not Ok: "
                    "{}.",
                    scriptFileName,
                    mstd::FileStatusMeta::toString(fileStatus)
                )
            );
        }

        const auto command = std::format(
            "python {} > {}",
            utilities::shellQuote(scriptFileName),
            utilities::shellQuote("pyscf.out")
        );

        _executeCommand(command, "PySCF");
    }

}   // namespace QM
