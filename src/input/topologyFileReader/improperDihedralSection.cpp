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

#include "improperDihedralSection.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "dihedralForceField.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "simulationBox.hpp"

namespace input::topology
{

    /**
     * @brief processes the improper section of the topology file
     *
     * @details one line consists of 5 elements (cannot be linker!):
     * 1. atom index 1
     * 2. atom index 2
     * 3. atom index 3
     * 4. atom index 4
     * 5. improper dihedral type
     *
     * @param lineElements
     * @param lineNumber the line number in the topology file being processed
     * @param data Reference to the TopologyProcessData object that holds the
     * simulation box, constraints, and force field information.
     *
     * @throws TopologyException if number of elements in line is
     * not 5
     * @throws TopologyException if atom indices are the same
     * (=same atoms)
     */
    void ImproperDihedralSection::processSection(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        TopologyProcessData      &data
    )
    {
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
        if (lineElements.size() != 5)
        {
            throw exc::TopologyException(
                std::format(
                    "Wrong number of arguments in topology file improper "
                    "dihedral "
                    "section at "
                    "line {} - number of elements has to be 5!",
                    lineNumber
                )
            );
        }
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

        auto atom1                = stoul(lineElements[0]);
        auto atom2                = stoul(lineElements[1]);
        auto atom3                = stoul(lineElements[2]);
        auto atom4                = stoul(lineElements[3]);
        auto improperDihedralType = DihedralId{stoul(lineElements[4])};

        auto atoms = std::vector{atom1, atom2, atom3, atom4};
        std::ranges::sort(atoms);
        const auto [it, end] = std::ranges::unique(atoms);
        atoms.erase(it, end);

        if (4 != atoms.size())
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file improper dihedral section at line {} - "
                    "atoms "
                    "cannot "
                    "be the same!",
                    lineNumber
                )
            );
        }

        auto &simBox = data.simulationBox;

        const auto [mol1, idx1] = simBox->findMoleculeByGlobalAtomIndex(atom1);
        const auto [mol2, idx2] = simBox->findMoleculeByGlobalAtomIndex(atom2);
        const auto [mol3, idx3] = simBox->findMoleculeByGlobalAtomIndex(atom3);
        const auto [mol4, idx4] = simBox->findMoleculeByGlobalAtomIndex(atom4);

        const auto mols     = {mol1, mol2, mol3, mol4};
        const auto atomIdxs = {idx1, idx2, idx3, idx4};

        auto improperFF =
            ff::DihedralForceField(mols, atomIdxs, improperDihedralType);

        data.forceField->addImproperDihedral(improperFF);
    }

    /**
     * @brief returns the keyword of the improper dihedral section
     *
     * @return "impropers"
     */
    std::string ImproperDihedralSection::keyword() { return "impropers"; }

    /**
     * @brief checks if improper dihedral sections ends normally
     *
     * @param endedNormal
     * @param lineNumber the line number in the topology file being processed
     *
     * @throws TopologyException if endedNormal is false
     */
    void ImproperDihedralSection::endedNormally(
        bool   endedNormal,
        size_t lineNumber
    ) const
    {
        if (!endedNormal)
        {
            throw exc::TopologyException(
                std::format(
                    "Topology file improper dihedral section at line {} - no "
                    "end "
                    "of "
                    "section found!",
                    lineNumber
                )
            );
        }
    }

}   // namespace input::topology
