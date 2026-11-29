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

#ifndef INPUT__MOLDESCRIPTOR_READER_HPP
#define INPUT__MOLDESCRIPTOR_READER_HPP

#include <fstream>
#include <string>
#include <vector>

#include "defaults.hpp"

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace molsys
{
    class MoleculeType;    // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

struct Settings;   // forward declaration

namespace input::molDescriptor
{
    void readMolDescriptor(
        molsys::SimulationBox &simulationBox,
        const Settings        &settings,
        out::LogOutput        &logOutput
    );

    /**
     * @class MoldescriptorReader
     *
     * @brief Reads a moldescriptor file
     *
     */
    class MoldescriptorReader
    {
       private:
        int           _lineNumber;
        std::string   _fileName = defaults::MOLDESCRIPTOR_FILE_DEFAULT;
        std::ifstream _fp;

       public:
        explicit MoldescriptorReader(std::string fileName);

        void read(
            molsys::SimulationBox &simulationBox,
            bool                   isNonCoulombicActive
        );
        void processMolecule(
            std::vector<std::string> &lineElements,
            molsys::SimulationBox    &simulationBox,
            bool                      isNonCoulombicActive
        );

       private:
        static void _checkQMReferenceEnergies(
            const std::vector<molsys::MoleculeType> &moleculeTypes
        );
        void _processQMReferenceEnergy(
            const std::vector<std::string> &lineElements,
            molsys::MoleculeType           &molecule
        ) const;

        static void _convertExternalToInternalAtomTypes(
            molsys::MoleculeType &molecule
        );
    };

}   // namespace input::molDescriptor

#endif   // INPUT__MOLDESCRIPTOR_READER_HPP
