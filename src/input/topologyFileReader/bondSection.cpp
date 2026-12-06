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

#include "bondSection.hpp"

#include <format>
#include <string>
#include <vector>

#include "bondForceField.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "simulationBox.hpp"

namespace input::topology
{

    /**
     * @brief processes the bond section of the topology file
     *
     * @details one line consists of 3 or 4 elements:
     * 1. atom index 1
     * 2. atom index 2
     * 3. bond type
     * 4. linker marked with a '*'
     *
     * @param lineElements
     * @param lineNumber the line number in the topology file being processed
     * @param data Reference to the TopologyProcessData object that holds the
     * simulation box, constraints, and force field information.
     *
     * @throws exc::TopologyException if number of elements in line is
     * not 3 or 4
     * @throws exc::TopologyException if atom indices are the same
     * (=same atoms)
     * @throws exc::TopologyException if forth element is not a '*'
     */
    void BondSection::processSection(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        TopologyProcessData      &data
    )
    {
        if (lineElements.size() != 3 && lineElements.size() != 4)
        {
            throw exc::TopologyException(

                std::format(
                    "Wrong number of arguments in topology file bond section "
                    "at "
                    "line {} - number of elements has to be 3 or 4!",
                    lineNumber
                )

            );
        }

        const auto atom1    = stoul(lineElements[0]);
        const auto atom2    = stoul(lineElements[1]);
        const auto bondType = BondId{stoul(lineElements[2])};
        auto       isLinker = false;

        if (4 == lineElements.size())
        {
            if (lineElements[3] == "*")
                isLinker = true;

            else
            {
                throw exc::TopologyException(
                    std::format(
                        "Forth entry in topology file in bond section has to "
                        "be a "
                        "\'*\' or empty at line {}!",
                        lineNumber
                    )
                );
            }
        }

        if (atom1 == atom2)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file bond section at line {} - atoms cannot be "
                    "the same!",
                    lineNumber
                )
            );
        }

        auto &simBox = data.simulationBox;

        const auto [mol1, atomIdx1] =
            simBox->findMoleculeByGlobalAtomIndex(atom1);
        const auto [mol2, atomIdx2] =
            simBox->findMoleculeByGlobalAtomIndex(atom2);

        auto bondFF =
            ff::BondForceField(mol1, mol2, atomIdx1, atomIdx2, bondType);
        bondFF.setIsLinker(isLinker);

        data.forceField->addBond(bondFF);
    }

    /**
     * @brief returns the keyword of the bond section
     *
     * @return "bonds"
     */
    std::string BondSection::keyword() { return "bonds"; }

    /**
     * @brief checks if bond sections ends normally
     *
     * @param endedNormal
     * @param lineNumber the line number in the topology file being processed
     *
     * @throws exc::TopologyException if endedNormal is false
     */
    void BondSection::endedNormally(bool endedNormal, size_t lineNumber) const
    {
        if (!endedNormal)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file bond section at line {} - no end of section "
                    "found!",
                    lineNumber
                )
            );
        }
    }

}   // namespace input::topology
