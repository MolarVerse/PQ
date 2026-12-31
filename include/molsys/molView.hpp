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

#ifndef MOLSYS__MOL_VIEW_HPP
#define MOLSYS__MOL_VIEW_HPP

#include <mstd/utils/members.hpp>
#include <type_traits>

#include "atomView.hpp"
#include "strongTypes.hpp"
#include "units/quantity.hpp"

namespace molsys
{
    class Molecule;
    class Atom;
    class Box;

    /**
     * @class BasicMolView
     * @brief Provides a view into a Molecule object, allowing access to its
     * atoms.
     *
     * @tparam Const A boolean template parameter that determines whether the
     * view is const or non-const.
     *
     * @details This class provides a lightweight interface to access the atoms
     * of a Molecule without copying them. It uses std::span to provide a view
     * into the underlying atom data, allowing for efficient iteration and
     * access.
     */
    template <bool Const>
    class BasicMolView
    {
        using MolT  = std::conditional_t<Const, const Molecule, Molecule>;
        using AtomT = std::conditional_t<Const, const Atom, Atom>;

        MolT            *_molInfo;
        std::span<AtomT> _atoms;

       public:
        BasicMolView(MolT &mol, std::span<AtomT> atoms);

        [[nodiscard]]
        const Pos3D &getAtomPosition(MolecularAtomIndex index) const;
        [[nodiscard]]
        std::vector<Pos3D> getAtomPositions() const;
        [[nodiscard]]
        const Vel3D &getAtomVelocity(MolecularAtomIndex index) const;
        [[nodiscard]]
        const Force3D &getAtomForce(MolecularAtomIndex index) const;
        [[nodiscard]]
        const ShiftForce3D &getAtomShiftForce(MolecularAtomIndex index) const;
        [[nodiscard]]
        Mass getMolMass() const;
        [[nodiscard]]
        size_t getNumberOfAtomTypes() const;
        [[nodiscard]]
        std::string getAtomName(MolecularAtomIndex index) const;
        [[nodiscard]]
        AtomNumber getAtomicNumber(MolecularAtomIndex index) const;
        [[nodiscard]]
        Mass getAtomMass(MolecularAtomIndex index) const;
        [[nodiscard]]
        Charge getPartialCharge(MolecularAtomIndex index) const;
        [[nodiscard]]
        AtomType getAtomType(MolecularAtomIndex index) const;
        [[nodiscard]]
        VdwType getInternalGlobalVDWType(MolecularAtomIndex index) const;
        [[nodiscard]]
        ExtVdwType getExternalGlobalVDWType(MolecularAtomIndex index) const;
        [[nodiscard]]
        std::vector<ExtVdwType> getExternalGlobalVDWTypes() const;
        [[nodiscard]]
        std::vector<Mass> getAtomMasses() const;
        [[nodiscard]]
        std::vector<Charge> getPartialCharges() const;
        [[nodiscard]]
        std::vector<AtomType> getAtomTypes() const;
        [[nodiscard]]
        std::vector<VdwType> getInternalGlobalVDWTypes() const;
        [[nodiscard]]
        BasicAtomView<Const> getAtomView(MolecularAtomIndex index) const;
        [[nodiscard]]
        auto getAtomViews() const;

        void calculateCenterOfMass(const Box &);
        void reconstructAtomsAroundCenterOfMass(const Box &);
        void scale(const QuantityTensor3D &scalingTensor, const Box &box);
        void scaleVelocity(const QuantityTensor3D &scalingTensor);
        void setPartialCharges(const std::vector<Charge> &partialCharges);
        void setAtomForcesToZero();
        void activateMolecule();
        void deactivateMolecule();
        void addAtomPosition(MolecularAtomIndex index, const Pos3D &position);
        void addAtomVelocity(MolecularAtomIndex index, const Vel3D &velocity);
        void addAtomForce(MolecularAtomIndex index, const Force3D &force);
        void addAtomShiftForce(
            MolecularAtomIndex  index,
            const ShiftForce3D &shiftForce
        );
        void setAtomPosition(MolecularAtomIndex index, const Pos3D &position);
        void setAtomVelocity(MolecularAtomIndex index, const Vel3D &velocity);
        void setAtomForce(MolecularAtomIndex index, const Force3D &force);
        void setAtomShiftForce(
            MolecularAtomIndex  index,
            const ShiftForce3D &shiftForce
        );

        GETTER(_molInfo);

        GETTER(_atoms);
        GETTER_INDEX(_atoms, MolecularAtomIndex);
    };

    /**
     * @brief checks if all molecules in the vector are inactive
     *
     * @details defined in the header so that the force fields, which call it
     * for every bond, angle and dihedral, can inline it
     *
     * @param molecules
     * @return true if all molecules are inactive
     * @return false otherwise
     */
    template <typename T>
    [[nodiscard]] inline bool allInactive(const std::vector<T> &molecules)
    {
        // nearly every molecule is active: answer from the first one, as the
        // inline checks of the force fields did, before looping
        if (molecules.front().get_molInfo()->get_isActive())
            return false;

        return std::ranges::all_of(
            molecules,
            [](const auto &molecule)
            { return !molecule.get_molInfo()->get_isActive(); }
        );
    }

    using MolView      = BasicMolView<false>;
    using ConstMolView = BasicMolView<true>;
}   // namespace molsys

#ifndef MOLSYS__MOL_VIEW_TPP
#include "molView.tpp"
#endif   // MOLSYS__MOL_VIEW_TPP

#endif   // MOLSYS__MOL_VIEW_HPP
