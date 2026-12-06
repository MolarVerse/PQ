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

#include "noseHooverSection.hpp"

#include <format>
#include <map>
#include <string>

#include "enums/rstMetaData.hpp"
#include "enums/thermostat.hpp"
#include "exceptions.hpp"
#include "settings.hpp"
#include "stringUtilities.hpp"
#include "thermostatSettings.hpp"
#include "units/units.hpp"

namespace input::restartFile
{

    /**
     * @brief reads one chi line of the Nose-Hoover chain
     *
     * @details The line is skipped without a Nose-Hoover thermostat and when
     * its level is above the chain length of this run, so a restart file can
     * start a run with another thermostat or a shorter chain.
     *
     * @param lineElements all elements of the line
     * @param lineNumber the line number in the rst file being processed
     * @param settings the simulation settings
     * @param simulationBox the simulation box (currently unused in this
     * function)
     *
     * @throws exc::RstFileException if the number of arguments is not
     * correct, the level is zero or the level appears twice
     */
    void NoseHooverSection::process(
        std::vector<std::string> &lineElements,
        size_t                   &lineNumber,
        Settings                 &settings,
        molsys::SimulationBox & /*simulationBox*/
    )
    {
        if (4 != lineElements.size())
        {
            throw exc::RstFileException(
                std::format(
                    "Error not enough arguments in line {} for a chi entry of "
                    "the "
                    "nose "
                    "hoover thermostat",
                    lineNumber
                )
            );
        }

        const auto idx  = stoul(lineElements[1]);
        const auto chi  = stod(lineElements[2]) * kcal_per_mol * s;
        const auto zeta = stod(lineElements[3]);

        auto &nhSettings = settings.noseHooverSettings;

        if (idx == 0)
        {
            throw exc::RstFileException(
                std::format(
                    "Error in line {} in restart file; chi index cannot be "
                    "zero",
                    lineNumber
                )
            );
        }

        const auto thermostatType =
            settings.thermostatSettings.get_thermostatType();

        if (thermostatType != ThermostatType::NOSE_HOOVER ||
            idx > nhSettings.get_nhChainLength())
        {
            return;
        }

        // the maps do not exist before the first chi line has been read
        auto chis  = std::map<size_t, Action>();
        auto zetas = std::map<size_t, Quantity>();

        if (nhSettings.isChiAndZetaSet())
        {
            chis  = nhSettings.get_chi();
            zetas = nhSettings.get_zeta();
        }

        auto [iterChi, chiIsInserted]   = chis.try_emplace(idx - 1, chi);
        auto [iterZeta, zetaIsInserted] = zetas.try_emplace(idx - 1, zeta);

        if (!chiIsInserted || !zetaIsInserted)
        {
            throw exc::RstFileException(
                std::format(
                    "Error in line {} in restart file; chi or zeta entry "
                    "already exists",
                    lineNumber
                )
            );
        }

        nhSettings.set_chiByUser(chis);
        nhSettings.set_zetaByUser(zetas);
    }

    /**
     * @brief returns the keyword of the section
     *
     * @return std::string RestartFileNHKeyWord
     */
    std::string NoseHooverSection::keyword()
    {
        return utilities::toLowerCopy(std::string(RestartFileNHKeyWord));
    }

}   // namespace input::restartFile
