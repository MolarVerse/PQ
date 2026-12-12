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

#ifndef MOLSYS__MOLECULE_HPP
#define MOLSYS__MOLECULE_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "atom.hpp"
#include "strongTypes.hpp"
#include "units/quantity.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    /**
     * @enum HybridZone
     * @brief Defines the zones for hybrid type calculations
     *
     * @details This enum categorizes molecules based on their distance from
     * the center of mass in hybrid calculations. The zones are assigned
     * concentrically based on radial distance thresholds.
     */
    enum class HybridZone : std::uint8_t
    {
        /** Default, molecule not assigned to any hybrid zone */
        NOT_HYBRID,

        /** Innermost region (distance ≤ core radius) */
        CORE,

        /** Inner zone layer region (core radius < distance ≤ layer radius -
           smoothing thickness) */
        LAYER,

        /** Transition region between inner and outer region (layer radius -
           smoothing thickness < distance ≤ layer radius) */
        SMOOTHING,

        /** Point charge region surrounding the inner region (layer radius <
           distance ≤ layer radius + point charge thickness) */
        POINT_CHARGE,

        /** Outer region beyond point charges (distance > layer radius + point
           charge thickness) */
        OUTER
    };

    /**
     * @class Molecule
     *
     * @brief containing all information about a molecule
     */
    class Molecule
    {
       private:
        std::string _name;
        MolType     _moltype;

        // set via molDescriptor not sum of partial charges!!!
        // 0 (neutral) as default when molecule has no moltype
        int _charge = 0;

        Pos3D _centerOfMass;

        std::vector<std::shared_ptr<Atom>> _atoms;

        // hybrid calculation related member variables
        HybridZone _hybridZone    = HybridZone::NOT_HYBRID;
        bool       _isActive      = true;
        bool       _isForcedCore  = false;
        bool       _isForcedLayer = false;
        bool       _isForcedOuter = false;

        std::optional<Quantity> _smoothingFactor;

       public:
        Molecule();
        explicit Molecule(std::string_view name);
        explicit Molecule(MolType moltype);

        void calculateCenterOfMass(const Box &);
        void reconstructAtomsAroundCenterOfMass(const Box &);
        void scale(const QuantityTensor3D &, const Box &);
        void scaleVelocity(const QuantityTensor3D &);

        [[nodiscard]] size_t                  getNumberOfAtomTypes() const;
        [[nodiscard]] std::vector<ExtVdwType> getExternalGlobalVDWTypes() const;

        [[nodiscard]] std::vector<Mass>   getAtomMasses() const;
        [[nodiscard]] Mass                getMolMass() const;
        [[nodiscard]] std::vector<Charge> getPartialCharges() const;

        [[nodiscard]] Quantity getSmoothingFactor() const;

        void setPartialCharges(const std::vector<Charge> &partialCharges);
        void setAtomForcesToZero();
        void activateMolecule();
        void deactivateMolecule();

        /****************************************
         * standard adder methods for atom data *
         *****************************************/

        void addAtom(const std::shared_ptr<Atom> &atom);
        void addAtomPosition(MolecularAtomIndex index, const Pos3D &position);
        void addAtomVelocity(MolecularAtomIndex index, const Vel3D &velocity);
        void addAtomForce(MolecularAtomIndex index, const Force3D &force);
        void addAtomShiftForce(
            MolecularAtomIndex  index,
            const ShiftForce3D &shiftForce
        );

        /*****************************************
         * standard setter methods for atom data *
         ****************************************/

        void setAtomPosition(MolecularAtomIndex index, const Pos3D &position);
        void setAtomVelocity(MolecularAtomIndex index, const Vel3D &velocity);
        void setAtomForce(MolecularAtomIndex index, const Force3D &force);
        void setAtomShiftForce(
            MolecularAtomIndex  index,
            const ShiftForce3D &shiftForce
        );

        /****************************************
         * standard getters for atom properties *
         *****************************************/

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

        [[nodiscard]] AtomNumber getAtomicNumber(
            MolecularAtomIndex index
        ) const;
        [[nodiscard]] const Mass   &getAtomMass(MolecularAtomIndex index) const;
        [[nodiscard]] const Charge &getPartialCharge(
            MolecularAtomIndex index
        ) const;
        [[nodiscard]] AtomType    getAtomType(MolecularAtomIndex index) const;
        [[nodiscard]] std::string getAtomName(MolecularAtomIndex index) const;
        [[nodiscard]]
        VdwType getInternalGlobalVDWType(MolecularAtomIndex index) const;

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] MolType getMoltype() const;
        [[nodiscard]] size_t  getNumberOfAtoms() const;
        [[nodiscard]] size_t  get_degreesOfFreedom() const;

        [[nodiscard]] int         getCharge() const;
        [[nodiscard]] std::string getName() const;

        [[nodiscard]] const Pos3D &getCenterOfMass() const;
        [[nodiscard]] HybridZone   getHybridZone() const;
        [[nodiscard]] bool         isActive() const;

        [[nodiscard]] Atom &getAtom(MolecularAtomIndex index);
        [[nodiscard]] std::vector<std::shared_ptr<Atom>>       &getAtoms();
        [[nodiscard]] const std::vector<std::shared_ptr<Atom>> &getAtoms(
        ) const;

        [[nodiscard]] bool isForcedCore() const;
        [[nodiscard]] bool isForcedLayer() const;
        [[nodiscard]] bool isForcedOuter() const;

        /***************************
         * standard setter methods *
         ***************************/

        void setName(std::string_view name);
        void setMoltype(MolType moltype);

        void setCharge(int charge);
        void setCenterOfMass(const Pos3D &centerOfMass);
        void setHybridZone(HybridZone hybridZone);
        void setSmoothingFactor(const Quantity &factor);

        void setForcedCore(bool isForcedCore);
        void setForcedLayer(bool isForcedLayer);
        void setForcedOuter(bool isForcedOuter);
    };

    inline MolType Molecule::getMoltype() const { return _moltype; }

    inline bool Molecule::isActive() const { return _isActive; }

}   // namespace molsys

#endif   // MOLSYS__MOLECULE_HPP
