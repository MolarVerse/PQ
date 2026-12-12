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

        /**************************
         * standard adder methods *
         **************************/

        void addAtomName(const std::string &atomName);
        void addExternalAtomType(ExtAtomType externalAtomType);
        void addPartialCharge(const Charge &partialCharge);
        void addExternalGlobalVDWType(ExtVdwType externalGlobalVDWType);

        void addExternalToInternalAtomTypeElement(ExtAtomType, AtomType);
        void addAtomType(AtomType atomType);

        /***************************
         * standard setter methods *
         ***************************/

        void setName(const std::string_view &name);

        void setNumberOfAtoms(size_t numberOfAtoms);
        void setMoltype(MolType moltype);

        void setCharge(int charge);
        void setQMReferenceEnergy(const EnergyPerMol &qmReferenceEnergy);
        void setPartialCharge(
            MolecularAtomIndex index,
            const Charge      &partialCharge
        );
        void setPartialCharges(const std::vector<Charge> &partialCharges);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] size_t      getNumberOfAtoms() const;
        [[nodiscard]] MolType     getMoltype() const;
        [[nodiscard]] ExtAtomType getExternalAtomType(
            MolecularAtomIndex index
        ) const;
        [[nodiscard]] AtomType getAtomType(MolecularAtomIndex index) const;
        [[nodiscard]] AtomType getInternalAtomType(ExtAtomType type) const;

        [[nodiscard]] int           getCharge() const;
        [[nodiscard]] EnergyPerMol  getQMReferenceEnergy() const;
        [[nodiscard]] bool          hasQMReferenceEnergy() const;
        [[nodiscard]] const Charge &getPartialCharge(
            MolecularAtomIndex index
        ) const;

        [[nodiscard]] const std::string &getName() const;
        [[nodiscard]] const std::string &getAtomName(
            MolecularAtomIndex index
        ) const;

        [[nodiscard]] const std::vector<std::string> &getAtomNames() const;
        [[nodiscard]]
        const std::vector<ExtAtomType> &getExternalAtomTypes() const;
        [[nodiscard]]
        const std::vector<ExtVdwType> &getExternalGlobalVDWTypes() const;
        [[nodiscard]] const std::vector<Charge> &getPartialCharges() const;

        [[nodiscard]]
        const std::map<ExtAtomType, AtomType> &getExternalToInternalAtomTypes(
        ) const;
    };

}   // namespace molsys

#endif   // MOLSYS__MOLECULE_TYPE_HPP
