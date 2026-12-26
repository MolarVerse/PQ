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

#include "molecule.hpp"

#include "strongTypes.hpp"

namespace molsys
{
    /**
     * @brief Construct a new Molecule object with the given first atom index
     * and number of atoms
     *
     * @param firstAtomIndex Index of the first atom in the molecule
     * @param numberOfAtoms Total number of atoms in the molecule
     */
    Molecule::Molecule(MolType moltype) : _moltype(moltype) {}

    /**
     * @brief Reconstruct a molecule with the specified first atom index and
     * number of atoms
     *
     * @param firstAtomIndex Index of the first atom in the molecule
     * @param numberOfAtoms Total number of atoms in the molecule
     *
     * @return A new Molecule object with the updated atom indices and count
     */
    Molecule Molecule::reconstruct(
        GlobalAtomIndex firstAtomIndex,
        size_t          numberOfAtoms
    ) const
    {
        Molecule mol(*this);
        mol._firstAtomIndex = firstAtomIndex;
        mol._numberOfAtoms  = numberOfAtoms;
        return mol;
    }

    /**
     * @brief return the smoothing factor of the molecule for hybrid
     * calculations
     *
     * @return double
     */
    Quantity Molecule::getSmoothingFactor() const
    {
        if (_smoothingFactor.has_value())
            return _smoothingFactor.value();

        throw std::runtime_error(
            "Smoothing factor is not set for this molecule."
        );
    }

}   // namespace molsys
