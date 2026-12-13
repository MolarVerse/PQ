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

#include <algorithm>

#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "units/units.hpp"

namespace molsys
{

    /**
     * @brief Construct a new Simulation Box object
     *
     * Initializes the simulation box with a default orthorhombic vacuum box.
     */
    SimulationBox::SimulationBox()
        : _box(
              std::make_shared<OrthorhombicBox>(OrthorhombicBox::makeVacuumBox()
              )
          )
    {
    }

    /************************
     *                      *
     * standard add methods *
     *                      *
     ************************/

    /**
     * @brief Add an atom to the simulation box
     *
     * @param atom
     */
    void SimulationBox::addAtom(const std::shared_ptr<Atom> &atom)
    {
        _atoms.push_back(atom);
    }

    /**
     * @brief Add a molecule to the simulation box
     *
     * @param molecule
     */
    void SimulationBox::addMolecule(const Molecule &molecule)
    {
        _molecules.push_back(molecule);
    }

    /**
     * @brief Add a molecule type to the simulation box
     *
     * @param molecule
     */
    void SimulationBox::addMoleculeType(const MoleculeType &molecule)
    {
        _moleculeTypes.push_back(molecule);
    }

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief Get the number of molecules
     *
     * @return size_t
     */
    size_t SimulationBox::getNumberOfMolecules() const
    {
        return _molecules.size();
    }

    /**
     * @brief Get the number of atoms
     *
     * @return size_t
     */
    size_t SimulationBox::getNumberOfAtoms() const { return _atoms.size(); }

    /**
     * @brief Get the number of QM atoms
     *
     * @return size_t
     */
    size_t SimulationBox::getNumberOfActiveAtoms() const
    {
        return static_cast<size_t>(std::ranges::distance(getActiveAtoms()));
    }

    /**
     * @brief Get the unique names of the QM atoms
     *
     * @return set<string>
     */
    std::set<std::string> SimulationBox::getUniqueActiveAtomNames() const
    {
        std::set<std::string> uniqueQMAtomNames;
        for (const auto &atom : getActiveAtoms())
            uniqueQMAtomNames.insert(atom->get_name());
        return uniqueQMAtomNames;
    }

    /**
     * @brief get atomic scalar forces
     *
     * @return std::vector<Force>
     */
    std::vector<Force> SimulationBox::getAtomicScalarForces() const
    {
        std::vector<Force> atomicScalarForces;
        atomicScalarForces.reserve(_atoms.size());

        for (const auto &atom : _atoms)
            atomicScalarForces.push_back(norm(atom->get_force()));

        return atomicScalarForces;
    }

    /**
     * @brief get atomic scalar forces old
     *
     * @return std::vector<Force>
     */
    std::vector<Force> SimulationBox::getAtomicScalarForcesOld() const
    {
        std::vector<Force> atomicScalarForces;
        atomicScalarForces.reserve(_atoms.size());

        for (const auto &atom : _atoms)
            atomicScalarForces.push_back(norm(atom->get_forceOld()));

        return atomicScalarForces;
    }

    /**
     * @brief get all positions of all atoms
     *
     * @return std::vector<Pos3D>
     */
    std::vector<Pos3D> SimulationBox::getPositions() const
    {
        std::vector<Pos3D> positions;
        positions.reserve(_atoms.size());

        for (const auto &atom : _atoms)
            positions.push_back(atom->get_position());

        return positions;
    }

    /**
     * @brief get all velocities of all atoms
     *
     * @return std::vector<Vel3D>
     */
    std::vector<Vel3D> SimulationBox::getVelocities() const
    {
        std::vector<Vel3D> velocities;
        velocities.reserve(_atoms.size());

        for (const auto &atom : _atoms)
            velocities.push_back(atom->get_velocity());

        return velocities;
    }

    /**
     * @brief get all forces of all atoms
     *
     * @return std::vector<Force3D>
     */
    std::vector<Force3D> SimulationBox::getForces() const
    {
        std::vector<Force3D> forces;
        forces.reserve(_atoms.size());

        for (const auto &atom : _atoms) forces.push_back(atom->get_force());

        return forces;
    }

    /**
     * @brief get all atomic numbers of all atoms
     *
     * @return std::vector<AtomNumber>
     */
    std::vector<AtomNumber> SimulationBox::getAtomicNumbers() const
    {
        std::vector<AtomNumber> atomicNumbers;
        atomicNumbers.reserve(_atoms.size());

        for (const auto &atom : _atoms)
            atomicNumbers.push_back(atom->get_atomicNumber());

        return atomicNumbers;
    }

    /**
     * @brief flattens positions of each QM atom into a single vector of doubles
     *
     * @return std::vector<double>
     */
    std::vector<double> SimulationBox::
        getFlattenedActiveAtomPositionsInAngstrom() const
    {
        std::vector<double> positions;

        auto addPositions = [&positions](const auto &atom)
        {
            const auto position =
                atom->get_position().numerical_value_in(angstrom);

            positions.push_back(position[0]);
            positions.push_back(position[1]);
            positions.push_back(position[2]);
        };

        std::ranges::for_each(getActiveAtoms(), addPositions);

        return positions;
    }

    /**********************************************
     *                                            *
     * Forwards the box methods to the box object *
     *                                            *
     **********************************************/

    /**
     * @brief applies periodic boundary conditions to a position
     *
     * @param position
     */
    void SimulationBox::applyPBC(Pos3D &position) const
    {
        _box->applyPBC(position);
    }

    /**
     * @brief scales the box
     *
     * @param scalingTensor
     */
    void SimulationBox::scaleBox(const QuantityTensor3D &scalingTensor)
    {
        _box->scaleBox(scalingTensor);
        calculateDensity();
    }

    /**
     * @brief calculates the volume
     *
     * @return Volume
     */
    Volume SimulationBox::getVolume() const { return _box->getVolume(); }

    /**
     * @brief gets the minimal box dimension
     *
     * @return Pos
     */
    Pos SimulationBox::getMinimalBoxDimension() const
    {
        return _box->getMinimalBoxDimension();
    }

    /**
     * @brief gets the box dimensions
     *
     * @return const Pos3D &
     */
    const Pos3D &SimulationBox::getBoxDimensions() const
    {
        return _box->get_boxDimensions();
    }

    /**
     * @brief gets the box angles
     *
     * @return const Angle3D &
     */
    const Angle3D &SimulationBox::getBoxAngles() const
    {
        return _box->getBoxAngles();
    }

}   // namespace molsys
