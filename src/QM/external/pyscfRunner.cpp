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

#include <format>
#include <fstream>
#include <mstd/file.hpp>
#include <mstd/file/file.hpp>
#include <string>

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
     * @param simulationBox Simulation box containing molecules and atoms.
     */
    void PySCFRunner::_writeCoordsFile(
        const molsys::SimulationBox &simulationBox
    )
    {
        const std::string fileName = "coords.xyz";
        std::ofstream     coordsFile(fileName);

        coordsFile << simulationBox.getNumberOfActiveAtoms() << "\n\n";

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
