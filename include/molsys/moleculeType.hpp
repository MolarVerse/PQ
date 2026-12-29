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

#ifndef MOLSYS__MOLECULE_TYPE_HPP
#define MOLSYS__MOLECULE_TYPE_HPP

#include <map>
#include <mstd/utils/members.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "strongTypes.hpp"

namespace molsys
{
    /**
     * @class MoleculeType
     *
     * @brief containing all information about a molecule type
     */
    class MoleculeType
    {
       private:
        std::string _name;

        MolType               _moltype;
        std::optional<size_t> _numberOfAtoms;

        int                         _charge = 0;
        std::optional<EnergyPerMol> _qmReferenceEnergy;

        std::vector<std::string> _atomNames;
        std::vector<AtomType>    _atomTypes;
        std::vector<ExtAtomType> _externalAtomTypes;
        std::vector<ExtVdwType>  _externalGlobalVDWTypes;
        std::vector<Charge>      _partialCharges;

        std::map<ExtAtomType, AtomType> _externalToInternalAtomTypes;

       public:
        MoleculeType() = default;
        explicit MoleculeType(MolType moltype);
        explicit MoleculeType(const std::string_view &name);

        [[nodiscard]] size_t getNumberOfAtomTypes() const;

        void setNumberOfAtoms(size_t numberOfAtoms);

        void setQMReferenceEnergy(const EnergyPerMol &qmReferenceEnergy);
        void set_partialCharge(
            MolecularAtomIndex index,
            const Charge      &partialCharge
        );

        void addExternalToInternalAtomTypeElement(ExtAtomType, AtomType);

        [[nodiscard]] size_t   getNumberOfAtoms() const;
        [[nodiscard]] AtomType getInternalAtomType(ExtAtomType type) const;

        [[nodiscard]] EnergyPerMol getQMReferenceEnergy() const;
        [[nodiscard]] bool         hasQMReferenceEnergy() const;

        CONST_GETTER_SETTER(_moltype);

        CONST_GETTER(_atomNames);
        CONST_GETTER(_externalAtomTypes);
        CONST_GETTER(_externalGlobalVDWTypes);
        CONST_GETTER_SETTER(_partialCharges);
        CONST_GETTER(_externalToInternalAtomTypes);
        CONST_GETTER_SETTER(_charge);
        CONST_GETTER_SETTER(_name);

        CONST_GETTER_INDEX(_externalAtomTypes, MolecularAtomIndex);
        CONST_GETTER_INDEX(_atomTypes, MolecularAtomIndex);
        CONST_GETTER_INDEX(_partialCharges, MolecularAtomIndex);
        CONST_GETTER_INDEX(_atomNames, MolecularAtomIndex);

        ADDER(_atomNames);
        ADDER(_externalAtomTypes);
        ADDER(_partialCharges);
        ADDER(_externalGlobalVDWTypes);
        ADDER(_atomTypes);
    };

}   // namespace molsys

#endif   // MOLSYS__MOLECULE_TYPE_HPP
