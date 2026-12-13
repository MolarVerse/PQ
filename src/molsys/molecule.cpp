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

#include <algorithm>
#include <iterator>
#include <numeric>

#include "atom.hpp"
#include "box.hpp"
#include "collectionUtilities.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"

namespace molsys
{

    Molecule::Molecule() : Molecule("") {}

    /**
     * @brief Construct a new Molecule:: Molecule object
     *
     * @param name
     */
    Molecule::Molecule(std::string_view name)
        : _name(name), _centerOfMass{Pos::zero(), Pos::zero(), Pos::zero()}
    {
    }

    /**
     * @brief Construct a new Molecule:: Molecule object
     *
     * @param moltype
     */
    Molecule::Molecule(MolType moltype) : _moltype(moltype) {}

    /**
     * @brief finds number of different atom types in molecule
     *
     * @return int
     */
    size_t Molecule::getNumberOfAtomTypes() const
    {
        std::vector<ExtAtomType> extAtomTypes;

        const auto fill                = std::back_inserter(extAtomTypes);
        auto       getExternalAtomType = [](const auto &atom)
        { return atom->get_externalAtomType(); };

        std::ranges::transform(_atoms, fill, getExternalAtomType);

        return utilities::getUniqueElements(extAtomTypes).size();
    }

    /**
     * @brief calculates the center of mass of the molecule
     *
     * @details distances are calculated relative to the first atom
     *
     * @param box
     */
    void Molecule::calculateCenterOfMass(const Box &box)
    {
        PosMass3D  comHelper     = PosMass::zero();
        const auto positionAtom1 = _atoms[0]->getPosition();

        for (const auto &atom : _atoms)
        {
            const auto mass     = atom->getMass();
            const auto position = atom->getPosition();
            const auto deltaPos = position - positionAtom1;

            comHelper += mass * (position - box.calcShiftVector(deltaPos));
        }

        _centerOfMass = comHelper / getMolMass();

        _centerOfMass -= box.calcShiftVector(_centerOfMass);
    }

    /**
     * @brief reconstructs atom positions around the current center-of-mass
     * image
     *
     * @details Molecules cut by the periodic box carry raw coordinate jumps
     * from the current box. Before a manostat changes the box, these jumps have
     * to be converted back to molecular internal vectors around the cached
     * molecular center of mass, otherwise the old box length leaks into
     * constrained intramolecular distances after the resize.
     *
     * @param box current simulation box
     */
    void Molecule::reconstructAtomsAroundCenterOfMass(const Box &box)
    {
        auto reconstructAtom = [&box, this](const auto &atom)
        {
            auto position  = atom->getPosition();
            position      -= box.calcShiftVector(position - _centerOfMass);
            atom->set_position(position);
        };

        std::ranges::for_each(_atoms, reconstructAtom);
    }

    /**
     * @brief scales the positions of the molecule by shifting the center of
     * mass
     *
     * @details the scaling tensor has to be given in simulation space (see
     * scaleVelocity). The box is only used to apply the periodic boundary
     * conditions.
     *
     * @param scalingTensor scaling tensor in simulation space
     * @param box
     */
    void Molecule::scale(const QuantityTensor3D &scalingTensor, const Box &box)
    {
        const auto shift = scalingTensor * _centerOfMass - _centerOfMass;

        auto scaleAtomPosition = [&box, shift](const auto &atom)
        {
            auto position  = atom->getPosition();
            position      += shift;

            box.applyPBC(position);

            atom->set_position(position);
        };

        std::ranges::for_each(_atoms, scaleAtomPosition);
    }

    /**
     * @brief scales the center-of-mass velocity of the molecule
     *
     * @details pressure scaling moves molecules by their center of mass. The
     * matching velocity scaling must not change the internal molecular
     * velocities. The scaling tensor has to be given in simulation space:
     * - fixed angles: T * S * T^-1 (S is the scaling tensor in orthogonal
     *   space)
     * - orthorhombic box: S (T is the identity)
     * - full anisotropic: S
     *
     * @param scalingTensor scaling tensor in simulation space
     */
    void Molecule::scaleVelocity(const QuantityTensor3D &scalingTensor)
    {
        Momentum3D centerOfMassVelocity = Momentum::zero();

        for (const auto &atom : _atoms)
            centerOfMassVelocity += atom->getMass() * atom->getVelocity();

        const auto comVelocity = centerOfMassVelocity / getMolMass();

        const auto scaledCenterOfMassVelocity = scalingTensor * comVelocity;

        const auto velocityShift = scaledCenterOfMassVelocity - comVelocity;

        auto shiftAtomVelocity = [velocityShift](const auto &atom)
        { atom->addVelocity(velocityShift); };

        std::ranges::for_each(_atoms, shiftAtomVelocity);
    }

    /**
     * @brief returns the external global vdw types of the atoms in the molecule
     *
     * @return std::vector<ExtVdwType>
     */
    std::vector<ExtVdwType> Molecule::getExternalGlobalVDWTypes() const
    {
        std::vector<ExtVdwType> externalGlobalVDWTypes;

        externalGlobalVDWTypes.reserve(_atoms.size());
        for (const auto &atom : _atoms)
            externalGlobalVDWTypes.push_back(atom->getExternalGlobalVDWType());

        return externalGlobalVDWTypes;
    }

    /**
     * @brief returns the atom masses of the atoms in the molecule
     *
     * @return std::vector<Mass>
     */
    std::vector<Mass> Molecule::getAtomMasses() const
    {
        std::vector<Mass> atomMasses(getNumberOfAtoms());

        for (size_t i = 0; i < getNumberOfAtoms(); ++i)
            atomMasses[i] = _atoms[i]->getMass();

        return atomMasses;
    }

    /**
     * @brief returns the partial charges of the atoms in the molecule
     *
     * @return std::vector<Charge>
     */
    std::vector<Charge> Molecule::getPartialCharges() const
    {
        std::vector<Charge> partialCharges(getNumberOfAtoms());

        for (size_t i = 0; i < getNumberOfAtoms(); ++i)
            partialCharges[i] = _atoms[i]->getPartialCharge();

        return partialCharges;
    }

    /**
     * @brief sets the partial charges of the atoms in the molecule
     *
     * @param partialCharges
     */
    void Molecule::setPartialCharges(const std::vector<Charge> &partialCharges)
    {
        for (size_t i = 0; i < getNumberOfAtoms(); ++i)
            _atoms[i]->set_partialCharge(partialCharges[i]);
    }

    /**
     * @brief sets the forces of the atoms in the molecule to zero
     *
     */
    void Molecule::setAtomForcesToZero()
    {
        std::ranges::for_each(
            _atoms,
            [](const auto &atom) { atom->set_forceToZero(); }
        );
    }

    /**
     * @brief activates the molecule and it's atoms for hybrid calculations
     *
     */
    void Molecule::activateMolecule()
    {
        _isActive = true;
        for (auto &atom : get_atoms()) atom->set_isActive(true);
    }

    /**
     * @brief deactivates the molecule and it's atoms for hybrid calculations
     *
     */
    void Molecule::deactivateMolecule()
    {
        _isActive = false;
        for (auto &atom : get_atoms()) atom->set_isActive(false);
    }

    /****************************************
     *                                      *
     * standard adder methods for atom data *
     *                                      *
     *****************************************/

    /**
     * @brief adds an atom to the molecule
     *
     * @param atom
     */
    void Molecule::addAtom(const std::shared_ptr<Atom> &atom)
    {
        _atoms.push_back(atom);
    }

    /**
     * @brief add a linalg::Vec3D to the current position of the atom by index
     *
     * @param index
     * @param position
     */
    void Molecule::addAtomPosition(
        MolecularAtomIndex index,
        const Pos3D       &position
    )
    {
        _atoms[index.get()]->addPosition(position);
    }

    /**
     * @brief  add a linalg::Vec3D to the current velocity of the atom by index
     *
     * @param index
     * @param velocity
     */
    void Molecule::addAtomVelocity(
        MolecularAtomIndex index,
        const Vel3D       &velocity
    )
    {
        _atoms[index.get()]->addVelocity(velocity);
    }

    /**
     * @brief add a Force3D to the current force of the atom by index
     *
     * @param index
     * @param force
     */
    void Molecule::addAtomForce(MolecularAtomIndex index, const Force3D &force)
    {
        _atoms[index.get()]->addForce(force);
    }

    /**
     * @brief add a ShiftForce3D to the current shift force of the atom by
     * index
     *
     * @param index
     * @param shiftForce
     */
    void Molecule::addAtomShiftForce(
        MolecularAtomIndex  index,
        const ShiftForce3D &shiftForce
    )
    {
        _atoms[index.get()]->addShiftForce(shiftForce);
    }

    /*****************************************
     *                                       *
     * standard setter methods for atom data *
     *                                       *
     ****************************************/

    /**
     * @brief set the position of the atom by index
     *
     * @param index
     * @param position
     */
    void Molecule::setAtomPosition(
        MolecularAtomIndex index,
        const Pos3D       &position
    )
    {
        _atoms[index.get()]->set_position(position);
    }

    /**
     * @brief set the velocity of the atom by index
     *
     * @param index
     * @param velocity
     */
    void Molecule::setAtomVelocity(
        MolecularAtomIndex index,
        const Vel3D       &velocity
    )
    {
        _atoms[index.get()]->set_velocity(velocity);
    }

    /**
     * @brief set the force of the atom by index
     *
     * @param index
     * @param force
     */
    void Molecule::setAtomForce(MolecularAtomIndex index, const Force3D &force)
    {
        _atoms[index.get()]->set_force(force);
    }

    /**
     * @brief set the ShiftForce3D of the atom by index
     *
     * @param index
     * @param shiftForce
     */
    void Molecule::setAtomShiftForce(
        MolecularAtomIndex  index,
        const ShiftForce3D &shiftForce
    )
    {
        _atoms[index.get()]->set_shiftForce(shiftForce);
    }

    /****************************************
     *                                      *
     * standard getters for atom properties *
     *                                      *
     *****************************************/

    /**
     * @brief returns the position of the atom by index
     *
     * @param index
     * @return const Pos3D&
     */
    const Pos3D &Molecule::getAtomPosition(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getPosition();
    }

    /**
     * @brief returns the positions of all atoms
     *
     * @return std::vector<Pos3D>
     */
    std::vector<Pos3D> Molecule::getAtomPositions() const
    {
        std::vector<Pos3D> positions;
        positions.reserve(_atoms.size());
        for (const auto &atom : _atoms)
            positions.push_back(atom->getPosition());

        return positions;
    }

    /**
     * @brief returns the velocity of the atom by index
     *
     * @param index
     * @return const Vel3D&
     */
    const Vel3D &Molecule::getAtomVelocity(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getVelocity();
    }

    /**
     * @brief returns the force of the atom by index
     *
     * @param index
     * @return const Force3D&
     */
    const Force3D &Molecule::getAtomForce(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getForce();
    }

    /**
     * @brief returns the shift force of the atom by index
     *
     * @param index
     * @return const ShiftForce3D&
     */
    const ShiftForce3D &Molecule::getAtomShiftForce(
        MolecularAtomIndex index
    ) const
    {
        return _atoms[index.get()]->getShiftForce();
    }

    /**
     * @brief returns the atomic number of the atom by index
     *
     * @param index
     * @return AtomNumber
     */
    AtomNumber Molecule::get_atomicNumber(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->get_atomicNumber();
    }

    /**
     * @brief returns the mass of the atom by index
     *
     * @param index
     * @return const Mass&
     */
    const Mass &Molecule::getAtomMass(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getMass();
    }

    /**
     * @brief returns the partial charge of the atom by index
     *
     * @param index
     * @return const Charge&
     */
    const Charge &Molecule::getPartialCharge(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getPartialCharge();
    }

    /**
     * @brief returns the atom type of the atom by index
     *
     * @param index
     * @return AtomType
     */
    AtomType Molecule::getAtomType(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getAtomType();
    }

    /**
     * @brief returns the internal global vdw type of the atom by index
     *
     * @param index
     * @return VdwType
     */
    VdwType Molecule::getInternalGlobalVDWType(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->getInternalGlobalVDWType();
    }

    /**
     * @brief returns the atom name of the atom by index
     *
     * @param index
     * @return std::string
     */
    std::string Molecule::getAtomName(MolecularAtomIndex index) const
    {
        return _atoms[index.get()]->get_name();
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief returns the number of atoms in the molecule
     *
     * @return size_t
     */
    size_t Molecule::getNumberOfAtoms() const { return _atoms.size(); }

    /**
     * @brief returns the molecular mass of the molecule
     *
     * @return Mass
     */
    Mass Molecule::getMolMass() const
    {
        return std::accumulate(
            _atoms.begin(),
            _atoms.end(),
            Mass::zero(),
            [](Mass sum, const auto &atom) { return sum + atom->getMass(); }
        );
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

    /**
     * @brief checks if all molecules in the vector are inactive
     *
     * @param molecules
     * @return true if all molecules are inactive
     * @return false otherwise
     */
    bool allInactive(const std::vector<Molecule *> &molecules)
    {
        return std::ranges::all_of(
            molecules,
            [](const auto *molecule) { return !molecule->get_isActive(); }
        );
    }

}   // namespace molsys
