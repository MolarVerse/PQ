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

#include "moleculeType.hpp"

#include "collectionUtilities.hpp"

namespace molsys
{
    /**
     * @brief Construct a new Molecule Type:: Molecule Type object
     *
     * @param moltype
     */
    MoleculeType::MoleculeType(MolType moltype) : _moltype(moltype) {}

    /**
     * @brief Construct a new Molecule Type:: Molecule Type object
     *
     * @param name
     */
    MoleculeType::MoleculeType(const std::string_view &name) : _name(name) {}

    /**
     * @brief finds number of different atom types in molecule
     *
     * @return size_t
     */
    size_t MoleculeType::getNumberOfAtomTypes() const
    {
        return utilities::getUniqueElements(_atomTypes).size();
    }

    /**
     * @brief adds an element to the externalToInternalAtomTypes map
     *
     * @param key
     * @param value
     */
    void MoleculeType::addExternalToInternalAtomTypeElement(
        ExtAtomType key,
        AtomType    value
    )
    {
        _externalToInternalAtomTypes.try_emplace(key, value);
    }

    /**
     * @brief sets the number of atoms in the molecule
     *
     * @param numberOfAtoms
     */
    void MoleculeType::setNumberOfAtoms(size_t numberOfAtoms)
    {
        _numberOfAtoms = numberOfAtoms;
    }

    /**
     * @brief sets the QM reference energy of the molecule type
     *
     * @details subtracted from the QM energy for each QM molecule of this
     * type in QM/MM simulations
     *
     * @param qmReferenceEnergy in kcal/mol
     */
    void MoleculeType::setQMReferenceEnergy(
        const EnergyPerMol &qmReferenceEnergy
    )
    {
        _qmReferenceEnergy = qmReferenceEnergy;
    }

    /**
     * @brief sets the partial charge of an atom
     *
     * @param index
     * @param partialCharge
     */
    void MoleculeType::set_partialCharge(
        MolecularAtomIndex index,
        const Charge      &partialCharge
    )
    {
        _partialCharges[index.get()] = partialCharge;
    }

    /**
     * @brief get the number of atoms in the molecule
     *
     * @return size_t
     */
    size_t MoleculeType::getNumberOfAtoms() const
    {
        if (_numberOfAtoms.has_value())
            return _numberOfAtoms.value();

        throw std::runtime_error(
            "Number of atoms is not set for this molecule."
        );
    }

    /**
     * @brief get the internal atom type of an atom
     *
     * @param type
     * @return AtomType
     */
    AtomType MoleculeType::getInternalAtomType(ExtAtomType type) const
    {
        return _externalToInternalAtomTypes.at(type);
    }

    /**
     * @brief get the QM reference energy of the molecule type
     *
     * @return EnergyPerMol the QM reference energy of the molecule type, 0 if
     * not set
     */
    EnergyPerMol MoleculeType::getQMReferenceEnergy() const
    {
        return _qmReferenceEnergy.value_or(EnergyPerMol::zero());
    }

    /**
     * @brief check if the QM reference energy of the molecule type is set
     *
     * @return bool
     */
    bool MoleculeType::hasQMReferenceEnergy() const
    {
        return _qmReferenceEnergy.has_value();
    }

}   // namespace molsys
