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

    /**************************
     *                        *
     * standard adder methods *
     *                        *
     **************************/

    /**
     * @brief adds an atom name to the atomNames vector
     *
     * @param atomName
     */
    void MoleculeType::addAtomName(const std::string &atomName)
    {
        _atomNames.push_back(atomName);
    }

    /**
     * @brief adds an external atom type to the externalAtomTypes vector
     *
     * @param externalAtomType
     */
    void MoleculeType::addExternalAtomType(ExtAtomType externalAtomType)
    {
        _externalAtomTypes.push_back(externalAtomType);
    }

    /**
     * @brief adds a partial charge to the partialCharges vector
     *
     * @param partialCharge
     */
    void MoleculeType::addPartialCharge(const Charge &partialCharge)
    {
        _partialCharges.push_back(partialCharge);
    }

    /**
     * @brief adds an external global VDW type to the externalGlobalVDWTypes
     * vector
     *
     * @param externalGlobalVDWType
     */
    void MoleculeType::addExternalGlobalVDWType(
        ExtVdwType externalGlobalVDWType
    )
    {
        _externalGlobalVDWTypes.push_back(externalGlobalVDWType);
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
     * @brief adds an atom type to the atomTypes vector
     *
     * @param atomType
     */
    void MoleculeType::addAtomType(AtomType atomType)
    {
        _atomTypes.push_back(atomType);
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief sets the name of the molecule
     *
     * @param name
     */
    void MoleculeType::setName(const std::string_view &name) { _name = name; }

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
     * @brief sets the moltype of the molecule
     *
     * @param moltype
     */
    void MoleculeType::setMoltype(MolType moltype) { _moltype = moltype; }

    /**
     * @brief sets the charge of the molecule
     *
     * @param charge
     */
    void MoleculeType::setCharge(int charge) { _charge = charge; }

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
    void MoleculeType::setPartialCharge(
        MolecularAtomIndex index,
        const Charge      &partialCharge
    )
    {
        _partialCharges[index.get()] = partialCharge;
    }

    /**
     * @brief sets the partial charges of the molecule
     *
     * @param partialCharges
     */
    void MoleculeType::setPartialCharges(
        const std::vector<Charge> &partialCharges
    )
    {
        _partialCharges = partialCharges;
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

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
     * @brief get the moltype of the molecule
     *
     * @return MolType
     */
    MolType MoleculeType::getMoltype() const { return _moltype; }

    /**
     * @brief get the external atom type of an atom
     *
     * @param index
     * @return ExtAtomType
     */
    ExtAtomType MoleculeType::getExternalAtomType(
        MolecularAtomIndex index
    ) const
    {
        return _externalAtomTypes[index.get()];
    }

    /**
     * @brief get the atom type of an atom
     *
     * @param index
     * @return AtomType
     */
    AtomType MoleculeType::getAtomType(MolecularAtomIndex index) const
    {
        return _atomTypes[index.get()];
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
     * @brief get the charge of the molecule
     *
     * @return int
     */
    int MoleculeType::getCharge() const { return _charge; }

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

    /**
     * @brief get the partial charge of an atom
     *
     * @param index
     * @return const Charge&
     */
    const Charge &MoleculeType::getPartialCharge(MolecularAtomIndex index) const
    {
        return _partialCharges[index.get()];
    }

    /**
     * @brief get the name of the molecule
     *
     * @return const std::string&
     */
    const std::string &MoleculeType::getName() const { return _name; }

    /**
     * @brief get the name of an atom
     *
     * @param index
     * @return const std::string&
     */
    const std::string &MoleculeType::getAtomName(MolecularAtomIndex index) const
    {
        return _atomNames[index.get()];
    }

    /**
     * @brief get the atom names of the molecule
     *
     * @return const std::vector<std::string>&
     */
    const std::vector<std::string> &MoleculeType::getAtomNames() const
    {
        return _atomNames;
    }

    /**
     * @brief get the external atom types of the molecule
     *
     * @return const std::vector<ExtAtomType>&
     */
    const std::vector<ExtAtomType> &MoleculeType::getExternalAtomTypes() const
    {
        return _externalAtomTypes;
    }

    /**
     * @brief get the external global VDW types of the molecule
     *
     * @return const std::vector<ExtVdwType>&
     */
    const std::vector<ExtVdwType> &MoleculeType::getExternalGlobalVDWTypes(
    ) const
    {
        return _externalGlobalVDWTypes;
    }

    /**
     * @brief get the partial charges of the molecule
     *
     * @return const std::vector<Charge>&
     */
    const std::vector<Charge> &MoleculeType::getPartialCharges() const
    {
        return _partialCharges;
    }

    /**
     * @brief get the external to internal atom types of the molecule
     *
     * @return std::map<ExtAtomType, AtomType>
     */
    const std::map<ExtAtomType, AtomType> &MoleculeType::
        getExternalToInternalAtomTypes() const
    {
        return _externalToInternalAtomTypes;
    }

}   // namespace molsys
