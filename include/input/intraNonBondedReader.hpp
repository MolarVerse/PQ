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

#ifndef INPUT__INTRA_NON_BONDED_READER_HPP
#define INPUT__INTRA_NON_BONDED_READER_HPP

#include <cstddef>
#include <fstream>
#include <iosfwd>
#include <string>

#include "strongTypes.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace intraNonBonded
{
    class IntraNonBonded;
}   // namespace intraNonBonded

struct Settings;   // forward declaration

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

namespace input::intraNonBondedReader
{
    void readIntraNonBondedFile(
        const Settings                 &settings,
        const molsys::SimulationBox    &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        out::LogOutput                 &logOutput
    );

    /**
     * @class IntraNonBondedReader
     *
     * @brief reads the intra non bonded interactions from the intraNonBonded
     * file
     */
    class IntraNonBondedReader
    {
       private:
        std::string   _fileName;
        std::ifstream _fp;

        size_t _lineNumber = 1;

       public:
        explicit IntraNonBondedReader(const std::string &fileName);

        void read(
            const molsys::SimulationBox    &simulationBox,
            intraNonBonded::IntraNonBonded &intraNonBonded
        );
        void processMolecule(
            MolType                         moleculeType,
            const molsys::SimulationBox    &simulationBox,
            intraNonBonded::IntraNonBonded &intraNonBonded
        );
        void checkDuplicates(
            const intraNonBonded::IntraNonBonded &intraNonBonded
        ) const;
        [[nodiscard]]
        MolType findMoleculeType(
            const std::string           &id,
            const molsys::SimulationBox &simulationBox
        ) const;

        void setFileName(const std::string_view &fileName);
        void reInitializeFp();
    };

}   // namespace input::intraNonBondedReader

#endif   // INPUT__INTRA_NON_BONDED_READER_HPP
