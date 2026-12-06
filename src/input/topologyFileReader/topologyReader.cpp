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

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "dihedralSection.hpp"
#include "distanceConstraintsSection.hpp"
#include "exceptionTypes.hpp"
#include "exceptions.hpp"
#include "improperDihedralSection.hpp"
#include "jCouplingSection.hpp"
#include "logOutput.hpp"
#include "settings.hpp"
#include "shakeSection.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "topologyReaderDetail.hpp"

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
     * @details Sets fileName and engine - also initializes the file pointer
     * _fp. Then all possible topology sections are added to _topologySections.
     *
     * @param fileName Name of the topology file
     * @param simulationBox Reference to the simulation box
     * @param forceField Pointer to the force field (can be nullptr)
     * @param constraints Pointer to the constraints (can be nullptr)
     */
    TopologyReader::TopologyReader(
        const std::string        &filename,
        molsys::SimulationBox    &simulationBox,
        ff::ForceField           *forceField,
        constraints::Constraints *constraints
    )
        : BeginEndReader<ExceptionType::TopologyError>(filename),
          _simBox(simulationBox)
    {
        if (forceField != nullptr)
        {
            _addSection(
                std::make_unique<BondSection>(
                    filename,
                    simulationBox,
                    *forceField
                )
            );
            _addSection(
                std::make_unique<AngleSection>(
                    filename,
                    simulationBox,
                    *forceField
                )
            );
            _addSection(
                std::make_unique<DihedralSection>(
                    filename,
                    simulationBox,
                    *forceField
                )
            );
            _addSection(
                std::make_unique<ImproperDihedralSection>(
                    filename,
                    simulationBox,
                    *forceField
                )
            );
            _addSection(
                std::make_unique<JCouplingSection>(
                    filename,
                    simulationBox,
                    *forceField
                )
            );
        }
        else
        {
            _addPossibleSectionName(BondSection::getTitleStatic());
            _addPossibleSectionName(AngleSection::getTitleStatic());
            _addPossibleSectionName(DihedralSection::getTitleStatic());
            _addPossibleSectionName(ImproperDihedralSection::getTitleStatic());
            _addPossibleSectionName(JCouplingSection::getTitleStatic());
        }

        if (constraints != nullptr)
        {
            _addSection(
                std::make_unique<ShakeSection>(
                    filename,
                    simulationBox,
                    *constraints
                )
            );
            _addSection(
                std::make_unique<DistanceConstraintsSection>(
                    filename,
                    simulationBox,
                    *constraints
                )
            );
        }
        else
        {
            _addPossibleSectionName(ShakeSection::getTitleStatic());
            _addPossibleSectionName(
                DistanceConstraintsSection::getTitleStatic()
            );
        }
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
    void TopologyReader::read()
    {
        // the molecules do not change while the topology is read: every atom
        // index of the file is found by a binary search instead of a walk
        const detail::AtomIndexLookupGuard lookup(_simBox);

        BeginEndReader<ExceptionType::TopologyError>::read();
    }

    /**
     * @brief wrapper to construct a TopologyReader and reads topology file
     *
     * @param settings Reference to the Settings object containing all the
     * necessary configuration for the simulation, including file paths and
     * force field settings.
     * @param simulationBox Reference to the simulation box
     * @param forceField Pointer to the force field (can be nullptr)
     * @param constraints Pointer to the constraints (can be nullptr)
     * @param logOutput Reference to the LogOutput object for logging messages.
     */
    void readTopologyFile(
        const Settings           &settings,
        molsys::SimulationBox    &simulationBox,
        ff::ForceField           *forceField,
        constraints::Constraints *constraints,
        out::LogOutput           &logOutput
    )
    {
        if (!isNeeded(settings))
            return;

        const auto &fileSettings = settings.fileSettings;
        if (!fileSettings.isTopologyFileNameSetByUser())
            throw exc::InputFileException(
                "Topology file needed for requested simulation setup"
            );

        const auto fileName = fileSettings.get_topologyFile();

        out::StdoutOutput::writeRead("Topology File", fileName);
        logOutput.writeRead("Topology File", fileName);

        TopologyReader
            topologyReader(fileName, simulationBox, forceField, constraints);
        topologyReader.read();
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

}   // namespace input::topology
