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

#include "ringPolymerRestartFileReader.hpp"

#include <format>
#include <string_view>
#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "stringUtilities.hpp"
#include "units/units.hpp"

namespace input::ringPolymer
{
    /**
     * @brief wrapper function to construct a RingPolymerRestartFileReader
     * object and call the read function
     *
     * @param engine
     */
    void readRingPolymerRestartFile(
        const Settings                     &settings,
        std::vector<molsys::SimulationBox> &beads
    )
    {
        const auto &fileSettings = settings.fileSettings;

        const auto fileName = fileSettings.get_rpmdStartFile();

        RingPolymerRestartFileReader reader(fileName, settings);

        reader.read(beads);
    }

    /**
     * @brief Construct a new Ring Polymer Restart File Reader:: Ring Polymer
     * Restart File Reader object
     *
     * @param fileName
     * @param engine
     */
    RingPolymerRestartFileReader::RingPolymerRestartFileReader(
        const std::string &fileName,
        const Settings    &settings
    )
        : _fileName(fileName), _fp(fileName), _settings(settings)
    {
    }

    /**
     * @brief Reads a .rpmd.rst file sets the ring polymer beads in the engine
     *
     */
    void RingPolymerRestartFileReader::read(
        std::vector<molsys::SimulationBox> &beads
    )
    {
        std::string              line;
        std::vector<std::string> lineElements;
        int                      lineNumber = 0;

        for (auto &bead : beads)
        {
            for (auto &atom : bead.get_atoms())
            {
                while (true)
                {
                    if (!getline(_fp, line))
                        throw exc::RingPolymerRestartFileException(
                            "Error reading ring polymer restart file"
                        );

                    line         = utilities::removeComments(line, "#");
                    lineElements = utilities::splitString(line);
                    ++lineNumber;

                    if (!lineElements.empty())
                        break;
                }

                // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
                if ((lineElements.size() != 21) && (lineElements.size() != 12))
                {
                    throw exc::RingPolymerRestartFileException(
                        std::format(
                            "Error in line {}: Atom section must have 12 or 21 "
                            "elements",
                            lineNumber
                        )
                    );
                }

                atom.set_position(
                    {stod(lineElements[3]) * angstrom,
                     stod(lineElements[4]) * angstrom,
                     stod(lineElements[5]) * angstrom}
                );

                atom.set_velocity(
                    {stod(lineElements[6]) * angstrom / s,
                     stod(lineElements[7]) * angstrom / s,
                     stod(lineElements[8]) * angstrom / s}
                );

                atom.set_force(
                    {stod(lineElements[9]) * kcal_per_mol / angstrom,
                     stod(lineElements[10]) * kcal_per_mol / angstrom,
                     stod(lineElements[11]) * kcal_per_mol / angstrom}
                );
                // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
            }
        }
    }

}   // namespace input::ringPolymer
