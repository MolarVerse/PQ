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

#include "guffNonCoulomb.hpp"

namespace pot
{

    /**
     * @brief resizes the outermost vector of the 4d vector _guffNonCoulombPairs
     *
     * @param numberOfMoleculeTypes
     */
    void GuffNonCoulomb::resizeGuff(size_t numberOfMoleculeTypes)
    {
        _guffNonCoulombPairs.resize(numberOfMoleculeTypes);
    }

    /**
     * @brief resizes the second outermost vector of the 4d vector
     * _guffNonCoulombPairs
     *
     * @param mol1
     * @param numberOfMoleculeTypes
     */
    void GuffNonCoulomb::resizeGuff(size_t mol1, size_t numberOfMoleculeTypes)
    {
        _guffNonCoulombPairs[mol1].resize(numberOfMoleculeTypes);
    }

    /**
     * @brief resizes the third outermost vector of the 4d vector
     * _guffNonCoulombPairs
     *
     * @param mol1
     * @param mol2
     * @param numberOfAtoms
     */
    void GuffNonCoulomb::resizeGuff(
        size_t mol1,
        size_t mol2,
        size_t numberOfAtoms
    )
    {
        _guffNonCoulombPairs[mol1][mol2].resize(numberOfAtoms);
    }

    /**
     * @brief resizes the innermost vector of the 4d vector _guffNonCoulombPairs
     *
     * @param mol1
     * @param mol2
     * @param atom1
     * @param numberOfAtoms
     */
    void GuffNonCoulomb::resizeGuff(
        size_t mol1,
        size_t mol2,
        size_t atom1,
        size_t numberOfAtoms
    )
    {
        _guffNonCoulombPairs[mol1][mol2][atom1].resize(numberOfAtoms);
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief sets the GuffNonCoulombicPair for the given indices
     *
     * @param indices
     * @param nonCoulombPair
     */
    void GuffNonCoulomb::setGuffNonCoulPair(
        const std::tuple<MolType, MolType, AtomType, AtomType> &indices,
        const std::shared_ptr<NonCoulombPair>                  &nonCoulombPair
    )
    {
        const auto mol1  = std::get<0>(indices).get() - 1;
        const auto mol2  = std::get<1>(indices).get() - 1;
        const auto atom1 = std::get<2>(indices).get();
        const auto atom2 = std::get<3>(indices).get();

        _guffNonCoulombPairs[mol1][mol2][atom1][atom2] = nonCoulombPair;
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief gets a shared pointer to a NonCoulombPair object
     *
     * @param indices
     * @return std::shared_ptr<NonCoulombPair>
     */
    std::shared_ptr<NonCoulombPair> GuffNonCoulomb::getNonCoulPair(
        const std::tuple<MolType, MolType, AtomType, AtomType> &indices,
        const std::pair<VdwType, VdwType> & /*vdwTypes*/
    ) const
    {
        const auto mol1  = std::get<0>(indices).get() - 1;
        const auto mol2  = std::get<1>(indices).get() - 1;
        const auto atom1 = std::get<2>(indices).get();
        const auto atom2 = std::get<3>(indices).get();

        return _guffNonCoulombPairs[mol1][mol2][atom1][atom2];
    }

    /**
     * @brief get the 4d vector of shared pointers to NonCoulombPair objects
     *
     * @details it is a 4d vector with the following structure:
     *         _guffNonCoulombPairs[m1][m2][a1][a2]
     *
     *
     * @return
     * std::vector<std::vector<std::vector<std::vector<std::shared_ptr<NonCoulombPair>>>>>>
     */
    std::vector<std::vector<std::vector<std::vector<std::shared_ptr<NonCoulombPair>>>>> GuffNonCoulomb::
        getNonCoulombPairs() const
    {
        return _guffNonCoulombPairs;
    }

    /**
     * @brief get the molecule type 1
     *
     * @param indices
     * @return size_t
     */
    size_t GuffNonCoulomb::getMolType1(const std::vector<size_t> &indices)
    {
        return indices[0];
    }

    /**
     * @brief get the molecule type 2
     *
     * @param indices
     * @return size_t
     */
    size_t GuffNonCoulomb::getMolType2(const std::vector<size_t> &indices)
    {
        return indices[1];
    }

    /**
     * @brief get the atom type 1
     *
     * @param indices
     * @return size_t
     */
    size_t GuffNonCoulomb::getAtomType1(const std::vector<size_t> &indices)
    {
        return indices[2];
    }

    /**
     * @brief get the atom type 2
     *
     * @param indices
     * @return size_t
     */
    size_t GuffNonCoulomb::getAtomType2(const std::vector<size_t> &indices)
    {
        return indices[3];
    }

}   // namespace pot
