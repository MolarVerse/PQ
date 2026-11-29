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

#include "topologyReader.hpp"

#include <string>
#include <vector>

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "dihedralSection.hpp"
#include "distanceConstraintsSection.hpp"
#include "exceptions.hpp"
#include "improperDihedralSection.hpp"
#include "jCouplingSection.hpp"
#include "logOutput.hpp"
#include "settings.hpp"
#include "shakeSection.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stringUtilities.hpp"
#include "topologyReaderDetail.hpp"
#include "topologySection.hpp"

namespace input::topology
{
    namespace detail
    {
        /**
         * @brief constructs the atom index lookup guard
         *
         * @param simulationBox the simulation box for which to build the atom
         * index lookup
         */
        AtomIndexLookupGuard::AtomIndexLookupGuard(
            molsys::SimulationBox &simulationBox
        )
            : _simulationBox(simulationBox)
        {
            _simulationBox->buildAtomIndexLookup();
        }

        /**
         * @brief destructs the atom index lookup guard
         *
         * @details clears the atom index lookup of the associated simulation
         * box
         */
        AtomIndexLookupGuard::~AtomIndexLookupGuard()
        {
            _simulationBox->clearAtomIndexLookup();
        }
    }   // namespace detail

    /**
     * @brief constructor
     *
     * @details Sets filename and engine - also initializes the file pointer
     * _fp. Then all possible topology sections are added to _topologySections.
     *
     * @param filename
     */
    TopologyReader::TopologyReader(const std::string &filename)
        : _fileName(filename), _fp(filename)
    {
        _topologySections.push_back(std::make_unique<ShakeSection>());
        _topologySections.push_back(std::make_unique<BondSection>());
        _topologySections.push_back(std::make_unique<AngleSection>());
        _topologySections.push_back(std::make_unique<DihedralSection>());
        _topologySections.push_back(
            std::make_unique<ImproperDihedralSection>()
        );
        _topologySections.push_back(
            std::make_unique<DistanceConstraintsSection>()
        );
        _topologySections.push_back(std::make_unique<JCouplingSection>());
    }

    /**
     * @brief reads topology file
     *
     * @details reads topology file line by line and determines which section
     * the line belongs to. Then the line is processed by the section.
     *
     * @throws exc::InputFileException if topology file does not exist
     *
     */
    void TopologyReader::read(TopologyProcessData &processData)
    {
        std::string              line;
        std::vector<std::string> lineElements;
        size_t                   lineNumber = 1;

        // the molecules do not change while the topology is read: every atom
        // index of the file is found by a binary search instead of a walk
        const detail::AtomIndexLookupGuard lookup(processData.simulationBox);

        while (getline(_fp, line))
        {
            line         = utilities::removeComments(line, "#");
            lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++lineNumber;
                continue;
            }

            auto *section = determineSection(lineElements);
            ++lineNumber;
            section->setFp(&_fp);
            section->process(lineElements, lineNumber, processData);
        }
    }

    /**
     * @brief determines which section of the topology file the header line
     * belongs to
     *
     * @param lineElements
     * @return TopologySection*
     *
     * @throws TopologyException if keyword is unknown or already
     * parsed
     */
    TopologySection *TopologyReader::determineSection(
        const std::vector<std::string> &lineElements
    )
    {
        const auto iterStart = _topologySections.begin();
        const auto iterEnd   = _topologySections.end();

        for (auto section = iterStart; section != iterEnd; ++section)
            if ((*section)->keyword() ==
                utilities::toLowerAndReplaceDashesCopy(lineElements[0]))
                return (*section).get();

        throw exc::TopologyException(
            "Unknown or already parsed keyword \"" + lineElements[0] +
            "\" in topology file"
        );
    }

    /**
     * @brief wrapper to construct a TopologyReader and reads topology file
     *
     * @param settings Reference to the Settings object containing all the
     * necessary configuration for the simulation, including file paths and
     * force field settings.
     * @param processData Reference to the TopologyProcessData object that
     * holds the simulation box, constraints, and force field information.
     * @param logOutput Reference to the LogOutput object for logging messages.
     */
    void readTopologyFile(
        const Settings      &settings,
        TopologyProcessData &processData,
        out::LogOutput      &logOutput
    )
    {
        if (!isNeeded(settings))
            return;

        const auto &fileSettings = settings.fileSettings;
        if (!fileSettings.isTopologyFileNameSetByUser())
            throw exc::InputFileException(
                "Topology file needed for requested simulation setup"
            );

        const auto filename = fileSettings.get_topologyFile();

        out::StdoutOutput::writeRead("Topology File", filename);
        logOutput.writeRead("Topology File", filename);

        TopologyReader topologyReader(filename);
        topologyReader.read(processData);
    }

    /**
     * @brief checks if reading topology file is needed
     *
     * @return true if shake is activated
     * @return true if force field is activated
     * @return false
     */
    bool isNeeded(const Settings &settings)
    {
        if (settings.constraintSettings.isActive() &&
            !settings.constraintSettings.isShakeSetBySystem())
            return true;

        if (settings.forceFieldSettings.isActive())
            return true;

        return false;
    }

    /**
     * @brief sets filename
     *
     * @param filename
     */
    void TopologyReader::setFilename(const std::string_view &filename)
    {
        _fileName = filename;
    }

}   // namespace input::topology
