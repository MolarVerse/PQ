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

#include "simulationBox.hpp"

#include <algorithm>
#include <format>
#include <optional>

#include "exceptions.hpp"
#include "molsysUtils.hpp"
#include "orthorhombicBox.hpp"
#include "randomNumberGenerator.hpp"
#include "stlVector.hpp"
#include "strongTypes.hpp"
#include "units/temperature.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d/vector3dClass.hpp"

namespace molsys
{

    /**
     * @brief finds molecule by moleculeType if size_t
     *
     * @param moleculeType
     * @return std::optional<MolView>
     */
    std::optional<ConstMolView> SimulationBox::findMolecule(
        MolType moleculeType
    ) const
    {
        for (MoleculeIndex i{0}; i < _molecules.size(); ++i)
        {
            const auto& molecule = _molecules[i.get()];
            if (molecule.get_moltype() == moleculeType)
                return getMolView(i);
        }

        return std::nullopt;
    }

    /**
     * @brief marks molecules with the given indices as forced-core molecules
     *
     * The forced-core, forced-layer, and forced-outer regions are mutually
     * exclusive. A molecule that is already assigned to either of the other
     * forced regions is rejected.
     *
     * @param moleculeIndices indices of molecules to assign to the forced-core
     * region
     *
     * @throw exc::UserInputException if molecule index is out of range
     * @throw exc::UserInputException if the molecule is already assigned to the
     * forced-layer or forced-outer region
     */
    void SimulationBox::setupForcedCoreMolecules(
        const std::vector<int>& moleculeIndices
    )
    {
        for (const auto index : moleculeIndices)
        {
            if (index < 0 || index >= static_cast<int>(_molecules.size()))
            {
                throw exc::UserInputException(
                    std::format(
                        "Forced CORE region molecule index {} out of range",
                        index
                    )
                );
            }

            auto& molecule = _molecules[static_cast<size_t>(index)];

            if (molecule.get_isForcedOuter() || molecule.get_isForcedLayer())
            {
                throw exc::UserInputException(
                    std::format(
                        "Ambiguous molecule index {} - molecule cannot be in "
                        "forced_core_list AND "
                        "forced_layer_list/forced_outer_list "
                        "at the same time",
                        index
                    )
                );
            }
            molecule.set_isForcedCore(true);
        }
    }

    /**
     * @brief marks molecules with the given indices as forced-layer molecules
     *
     * The forced-core, forced-layer, and forced-outer regions are mutually
     * exclusive. A molecule that is already assigned to either of the other
     * forced regions is rejected.
     *
     * @param moleculeIndices indices of molecules to assign to the forced-layer
     * region
     *
     * @throw exc::UserInputException if molecule index is out of range
     * @throw exc::UserInputException if the molecule is already assigned to the
     * forced-core or forced-outer region
     */
    void SimulationBox::setupForcedLayerMolecules(
        const std::vector<int>& moleculeIndices
    )
    {
        for (const auto index : moleculeIndices)
        {
            if (index < 0 || index >= static_cast<int>(_molecules.size()))
            {
                throw exc::UserInputException(
                    std::format(
                        "Forced Layer region molecule index {} out of range",
                        index
                    )
                );
            }

            auto& molecule = _molecules[static_cast<size_t>(index)];

            if (molecule.get_isForcedCore() || molecule.get_isForcedOuter())
            {
                throw exc::UserInputException(
                    std::format(
                        "Ambiguous molecule index {} - molecule cannot be in "
                        "forced_layer_list AND "
                        "forced_core_list/forced_outer_list "
                        "at the same time",
                        index
                    )
                );
            }

            molecule.set_isForcedLayer(true);
        }
    }

    /**
     * @brief marks molecules with the given indices as forced-outer molecules
     *
     * The forced-core, forced-layer, and forced-outer regions are mutually
     * exclusive. A molecule that is already assigned to either of the other
     * forced regions is rejected.
     *
     * @param moleculeIndices indices of molecules to assign to the forced-outer
     * region
     *
     * @throw exc::UserInputException if molecule index is out of range
     * @throw exc::UserInputException if the molecule is already assigned to the
     * forced-core or forced-layer region
     */
    void SimulationBox::setupForcedOuterMolecules(
        const std::vector<int>& moleculeIndices
    )
    {
        for (const auto index : moleculeIndices)
        {
            if (index < 0 || index >= static_cast<int>(_molecules.size()))
            {
                throw exc::UserInputException(
                    std::format(
                        "Forced outer region molecule index {} out of range",
                        index
                    )
                );
            }

            auto& molecule = _molecules[static_cast<size_t>(index)];

            if (molecule.get_isForcedCore() || molecule.get_isForcedLayer())
            {
                throw exc::UserInputException(
                    std::format(
                        "Ambiguous molecule index {} - molecule cannot be in "
                        "forced_outer_list AND "
                        "forced_core_list/forced_layer_list "
                        "at the same time",
                        index
                    )
                );
            }
            molecule.set_isForcedOuter(true);
        }
    }

    /**
     * @brief find moleculeType by moleculeType if size_t
     *
     * @param molType
     * @return Molecule
     *
     * @throw exc::RstFileException if molecule type not found
     */
    const MoleculeType& SimulationBox::findMoleculeType(MolType molType) const
    {
        auto isMoleculeType = [molType](const auto& mol)
        { return mol.get_moltype() == molType; };

        const auto molecule =
            std::ranges::find_if(_moleculeTypes, isMoleculeType);

        if (molecule != _moleculeTypes.end())
            return *molecule;

        throw exc::RstFileException(
            std::format("Molecule type {} not found", molType.toString())
        );
    }

    /**
     * @brief find moleculeType by moleculeType if size_t
     *
     * @param molType
     * @return Molecule
     *
     * @throw exc::RstFileException if molecule type not found
     */
    MoleculeType& SimulationBox::findMoleculeType(MolType molType)
    {
        auto isMoleculeType = [molType](const auto& mol)
        { return mol.get_moltype() == molType; };

        const auto molecule =
            std::ranges::find_if(_moleculeTypes, isMoleculeType);

        if (molecule != _moleculeTypes.end())
            return *molecule;

        throw exc::RstFileException(
            std::format("Molecule type {} not found", molType.toString())
        );
    }

    /**
     * @brief checks if molecule type exists by moleculeType id size_t
     *
     * @param moleculeType
     * @return true
     * @return false
     */
    bool SimulationBox::moleculeTypeExists(MolType moleculeType) const
    {
        auto isMoleculeType = [moleculeType](const auto& mol)
        { return mol.get_moltype() == moleculeType; };

        const auto molType =
            std::ranges::find_if(_moleculeTypes, isMoleculeType);

        return molType != _moleculeTypes.end();
    }

    /**
     * @brief find molecule type by string id
     *
     * @details return an optional - if moleculeType found it returns the
     * moleculeType as a MolType otherwise it returns nullopt
     *
     * @param moleculeType
     * @return std::optional<MolType>
     */
    std::optional<MolType> SimulationBox::findMoleculeTypeByString(
        const std::string& moleculeType
    ) const
    {
        auto isMoleculeName = [&moleculeType](const auto& mol)
        { return mol.get_name() == moleculeType; };

        const auto molecule =
            std::ranges::find_if(_moleculeTypes, isMoleculeName);

        if (molecule != _moleculeTypes.end())
            return molecule->get_moltype();
        return std::nullopt;
    }

    /**
     * @brief builds the table that makes findMoleculeByGlobalAtomIndex a
     * binary search instead of a walk over all molecules
     *
     * @details Reading a topology file looks up up to four atoms per line, so
     * with the walk its cost grew with atoms times molecules. The table is not
     * kept up to date: build it when the molecules are final and clear it
     * afterwards. A table that does not fit the number of molecules is
     * ignored.
     */
    void SimulationBox::buildAtomIndexLookup()
    {
        _atomIndexOffsets.clear();
        _atomIndexOffsets.reserve(_molecules.size() + 1);
        _atomIndexOffsets.emplace_back(size_t{0});

        for (const auto& molecule : _molecules)
        {
            _atomIndexOffsets.emplace_back(
                _atomIndexOffsets.back().get() + molecule.get_numberOfAtoms()

            );
        }
    }

    /**
     * @brief drops the table of buildAtomIndexLookup
     */
    void SimulationBox::clearAtomIndexLookup() { _atomIndexOffsets.clear(); }

    /**
     * @brief removes all atoms from the flat atom storage
     */
    void SimulationBox::clearAtoms() { _atoms.clear(); }

    /**
     * @brief find molecule by atom index
     *
     * @details return a pair of a pointer to the molecule and the index of the
     * atom in the molecule. The global atom index starts at 1. With the table
     * of buildAtomIndexLookup this is a binary search, otherwise a walk over
     * the molecules; an index that is not found (0 or too large) is always
     * reported by the walk.
     *
     * @param atomIndex
     * @return pair<Molecule *, AtomIndex>
     */
    std::pair<MolView, MolecularAtomIndex> SimulationBox::
        findMoleculeByGlobalAtomIndex(GlobalAtomIndex atomIndex)
    {
        // TODO(97gamjal): https://github.com/MolarVerse/PQ/issues/1519
        // implement clean split between global 0 and 1-based indexing for atom
        // indices
        if (_atomIndexOffsets.size() == _molecules.size() + 1 &&
            atomIndex > 0 && atomIndex <= _atomIndexOffsets.back())
        {
            // first molecule whose cumulative atom count reaches the index
            const auto next = std::ranges::lower_bound(
                _atomIndexOffsets.begin() + 1,
                _atomIndexOffsets.end(),
                atomIndex
            );
            const auto moleculeIndex = static_cast<size_t>(
                std::distance(_atomIndexOffsets.begin() + 1, next)
            );
            const auto index =
                atomIndex.get() - _atomIndexOffsets[moleculeIndex].get() - 1;

            return std::make_pair(
                getMolView(MoleculeIndex{moleculeIndex}),
                MolecularAtomIndex{index}
            );
        }

        size_t sum = 0;

        for (MoleculeIndex molIndex{0}; molIndex < _molecules.size();
             ++molIndex)
        {
            const auto nAtomsInMolecule =
                _molecules[molIndex.get()].get_numberOfAtoms();
            sum += _molecules[molIndex.get()].get_numberOfAtoms();

            if (sum >= atomIndex)
            {
                if (atomIndex == 0)
                    break;
                const auto index =
                    atomIndex.get() - (sum - nAtomsInMolecule) - 1;
                return std::make_pair(
                    getMolView(molIndex),
                    MolecularAtomIndex{index}
                );
            }
        }

        throw exc::UserInputException(
            std::format(
                "Atom index {} out of range - total number of atoms: {}",
                atomIndex.toString(),
                sum
            )
        );
    }

    /**
     * @brief find necessary molecule types
     *
     * @details The user can specify more molecule types in the moldescriptor
     * file than actually necessary in the simulation. This function returns
     * only the molecule types which are also present in the simulation box in
     * _molecules.
     *
     * @return std::vector<Molecule>
     */
    std::vector<MoleculeType> SimulationBox::findNecessaryMoleculeTypes() const
    {
        std::vector<MoleculeType> neededMolTypes;

        auto searchMoleculeTypes = [&neededMolTypes, this](const auto& molecule)
        {
            auto predicate = [&molecule](const auto& moleculeType)
            { return molecule.get_moltype() == moleculeType.get_moltype(); };

            const auto molType =
                std::ranges::find_if(neededMolTypes, predicate);

            if (molType == neededMolTypes.end() &&
                molecule.get_moltype() != MolType{0})
                neededMolTypes.push_back(findMoleculeType(molecule.get_moltype()
                ));
        };

        std::ranges::for_each(_molecules, searchMoleculeTypes);

        return neededMolTypes;
    }

    /**
     * @brief set partial charges of molecules from molecule types
     *
     * @throw exc::UserInputException if molecule type not found in
     * _moleculeTypes
     *
     */
    void SimulationBox::setPartialChargesOfMoleculesFromMoleculeTypes()
    {
        auto setPartialCharges =
            [&moleculeTypes = _moleculeTypes](auto molecule)
        {
            const auto& moltype = molecule.get_molInfo()->get_moltype();

            auto predicate = [&moltype](const auto& moleculeType)
            { return moltype == moleculeType.get_moltype(); };

            const auto molType = std::ranges::find_if(moleculeTypes, predicate);

            if (molType != moleculeTypes.end())
                molecule.setPartialCharges(molType->get_partialCharges());

            else if (moltype != MolType{0})
            {
                throw exc::UserInputException(
                    std::format(
                        "Molecule type {} not found in molecule types",
                        moltype.toString()
                    )
                );
            }
        };

        std::ranges::for_each(getMolViews(), setPartialCharges);
    }

    /**
     * @brief make external to internal global vdw types map
     *
     * @details the function consists of multiple steps:
     * 1) fill the external global vdw types vector with all external global vdw
     * types from all molecules 2) sort and erase duplicates 3) fill the
     * external to internal global vdw types map - internal vdw types are
     * defined via increasing indices 4) set the internal global vdw types for
     * all molecules
     *
     */
    void SimulationBox::setupExternalToInternalGlobalVdwTypesMap()
    {
        /****************************************************************************
         * 1) fill the external global vdw types vector with all external global
         *vdw types from all molecules
         ****************************************************************************/

        auto fillExtGlobalVdwTypes =
            [&extGlobalVdwTypes = _externalGlobalVdwTypes](auto& molType)
        {
            extGlobalVdwTypes.insert(
                extGlobalVdwTypes.end(),
                molType.get_externalGlobalVDWTypes().begin(),
                molType.get_externalGlobalVDWTypes().end()
            );
        };

        std::ranges::for_each(_moleculeTypes, fillExtGlobalVdwTypes);

        /********************************
         * 2) sort and erase duplicates *
         ********************************/

        std::ranges::sort(_externalGlobalVdwTypes);
        const auto duplicates = std::ranges::unique(_externalGlobalVdwTypes);
        _externalGlobalVdwTypes.erase(duplicates.begin(), duplicates.end());

        /***********************************************************************
         * 3) fill the external to internal global vdw types map - internal vdw
         *types are defined via increasing indices
         ***********************************************************************/

        // c++23 with std::ranges::views::enumerate
        const size_t size = _externalGlobalVdwTypes.size();
        for (size_t i = 0; i < size; ++i)
        {
            const auto type = _externalGlobalVdwTypes[i];
            _externalToInternalGlobalVDWTypes.try_emplace(type, i);
        }

        /**********************************************************
         * 4) set the internal global vdw types for all molecules *
         * ********************************************************/

        auto setIntGlobalVdwTypes = [this](auto molecule)
        {
            for (auto& atom : molecule.get_atoms())
            {
                const auto extType = atom.get_externalGlobalVDWType();

                atom.set_internalGlobalVDWType(
                    _externalToInternalGlobalVDWTypes.at(extType)
                );
            }
        };

        std::ranges::for_each(getMolViews(), setIntGlobalVdwTypes);
    }

    /**
     * @brief calculate degrees of freedom
     *
     */
    void SimulationBox::calculateDegreesOfFreedom()
    {
        const auto nAtoms = getNumberOfAtoms();

        _degreesOfFreedom = (3 * nAtoms) - 3;
    }

    /**
     * @brief calculate total mass of simulationBox
     *
     */
    void SimulationBox::calculateTotalMass()
    {
        _totalMass = Mass::zero();

        auto accumulateMass = [this](const auto& atom)
        { _totalMass += atom.get_mass(); };

        std::ranges::for_each(_atoms, accumulateMass);
    }

    /**
     * @brief calculate center of mass of simulationBox
     *
     */
    void SimulationBox::calculateCenterOfMass()
    {
        _centerOfMass =
            calcCenter<CenterType::CenterOfMass>(_atoms, *_box, _totalMass);
    }

    /**
     * @brief calculate center of mass of all molecules
     *
     */
    void SimulationBox::calculateCenterOfMassMolecules()
    {
        auto calcCenterOfMassMolecule = [this](auto molecule)
        { molecule.calculateCenterOfMass(*_box); };

        std::ranges::for_each(getMolViews(), calcCenterOfMassMolecule);
    }

    /**
     * @brief moves the active atoms to whole molecules next to each other
     *
     * @details Each atom goes to its minimum image relative to the first atom
     * of its molecule, and each molecule to the minimum image of its first
     * atom relative to the first active atom. Programs without a cell need
     * this, because PQ wraps every atom into the box on its own. Atoms that
     * are already whole and close together keep their positions exactly.
     */
    void SimulationBox::unwrapActiveMolecules()
    {
        std::optional<Pos3D> reference;

        for (auto molecule : getActiveMolViews())
        {
            const auto anchor = molecule.getAtomPosition(MolecularAtomIndex{0});

            if (!reference)
            {
                reference = anchor;
            }

            const auto moleculeShift =
                calcMinimumImageShift(anchor - *reference);

            for (auto& atom : molecule.get_atoms())
            {
                const auto position = atom.get_position();
                atom.set_position(
                    position - calcMinimumImageShift(position - anchor) -
                    moleculeShift
                );
            }
        }
    }

    /**
     * @brief calculate momentum of simulationBox
     *
     * @return Momentum3D
     */
    Momentum3D SimulationBox::calculateMomentum()
    {
        Momentum3D momentum = Momentum::zero();

        auto accumulateAtomicMomentum = [&momentum](const auto& atom)
        { momentum += atom.get_mass() * atom.get_velocity(); };

        std::ranges::for_each(_atoms, accumulateAtomicMomentum);

        return momentum;
    }

    /**
     * @brief calculate angular momentum of simulationBox
     *
     */
    AngularMomentum3D SimulationBox::calculateAngularMomentum(
        const Momentum3D& momentum
    )
    {
        AngularMomentum3D angularMom = AngularMomentum::zero();

        calculateCenterOfMass();

        auto accumulateAngularMomentum = [&angularMom](const auto& atom)
        {
            const auto mass = atom.get_mass();
            angularMom +=
                mass * cross(atom.get_position(), atom.get_velocity());
        };

        std::ranges::for_each(_atoms, accumulateAngularMomentum);

        angularMom -= cross(_centerOfMass, momentum / _totalMass) * _totalMass;

        return angularMom;
    }

    /**
     * @brief calculate total force of simulationBox as scalar
     *
     * @return Force
     */
    Force SimulationBox::calculateTotalForce() const
    {
        const auto totalForce = calculateTotalForceVector();

        return norm(totalForce);
    }

    /**
     * @brief calculate total force of simulationBox as vector
     *
     * @return Force3D
     */
    Force3D SimulationBox::calculateTotalForceVector() const
    {
        Force3D totalForce = Force::zero();

        auto accumulateForce = [&totalForce](const auto& atom)
        { totalForce += atom.get_force(); };

        std::ranges::for_each(_atoms, accumulateForce);

        return totalForce;
    }

    /**
     * @brief calculate RMS force of simulationBox
     *
     * @return Force
     */
    Force SimulationBox::calculateRMSForce() const
    {
        const auto scalarForces = getAtomicScalarForces();

        return stl::rms(scalarForces);
    }

    /**
     * @brief calculate max scalar force of simulationBox
     *
     * @return Force
     */
    Force SimulationBox::calculateMaxForce() const
    {
        const auto scalarForces = getAtomicScalarForces();

        return stl::max(scalarForces);
    }

    /**
     * @brief calculate rms old force of simulationBox
     *
     * @return Force
     */
    Force SimulationBox::calculateRMSForceOld() const
    {
        const auto scalarForces = getAtomicScalarForcesOld();

        return stl::rms(scalarForces);
    }

    /**
     * @brief calculate max force old of simulationBox
     *
     * @return Force
     */
    Force SimulationBox::calculateMaxForceOld() const
    {
        const auto scalarForces = getAtomicScalarForcesOld();

        return stl::max(scalarForces);
    }

    /**
     * @brief calculate temperature of simulationBox
     *
     */
    Temperature SimulationBox::calculateTemperature()
    {
        MassVelSquared twoEkinSum = MassVelSquared::zero();

        auto accumulateTemperature = [&twoEkinSum](const auto& atom)
        { twoEkinSum += atom.get_mass() * normSquared(atom.get_velocity()); };

        std::ranges::for_each(_atoms, accumulateTemperature);

        const auto temperature =
            twoEkinSum / static_cast<double>(_degreesOfFreedom) / gas_constant;

        return Temperature(temperature);
    }

    /**
     * @brief checks if the coulomb radius cut off is smaller than half of the
     * minimal box dimension
     *
     * @throw exc::UserInputException if coulomb radius cut off is larger than
     * half of the minimal box dimension
     */
    void SimulationBox::checkCoulRadiusCutoff(
        const ExceptionType& exceptionType,
        const Distance&      coulombRadiusCutoff
    ) const
    {
        if (getMinimalBoxDimension() < 2.0 * coulombRadiusCutoff)
        {
            const std::string message =
                "Coulomb radius cut off is larger than half of the minimal box "
                "dimension";

            if (exceptionType == ExceptionType::ManostatError)
                throw exc::ManostatException(message);

            throw exc::UserInputException(message);
        }
    }

    /**
     * @brief calculate density of simulationBox
     *
     */
    void SimulationBox::calculateDensity()
    {
        const auto volume = _box->getVolume();
        _density          = _totalMass / volume / avogadro_constant;
    }

    /**
     * @brief calculate box dimensions from density
     *
     */
    Pos3D SimulationBox::calcBoxDimFromDensity() const
    {
        return OrthorhombicBox::calcBoxDimFromDensity(_totalMass, _density);
    }

    /**
     * @brief calculate shift vector for a given position
     *
     */
    Pos3D SimulationBox::calcShiftVector(const Pos3D& position) const
    {
        return _box->calcShiftVector(position);
    }

    /**
     * @brief lattice vector from the minimum image of vec to vec
     *
     * @details In a triclinic cell rounding the fractional coordinates does
     * not always give the nearest image, so the image comes from applyPBC.
     * The result is an exact lattice vector, zero if vec is its own image.
     *
     * @param vec
     * @return Pos3D
     */
    Pos3D SimulationBox::calcMinimumImageShift(const Pos3D& vec) const
    {
        auto image = vec;
        _box->applyPBC(image);

        return _box->calcShiftVector(vec - image);
    }

    /**
     * @brief calculate the total charge of all active molecules
     *
     * @return int
     */
    int SimulationBox::calcActiveMolCharge() const
    {
        int charge = 0;

        for (const auto& mol : getActiveMolViews())
            charge += mol.get_molInfo()->get_charge();

        return charge;
    }

    /**
     * @brief initialize positions of all atoms
     *
     */
    void SimulationBox::initPositions(
        double                 displacement,
        const GeneralSettings& generalSettings
    )
    {
        auto rng = rng::RandomNumberGenerator::create(generalSettings);

        auto displacePositions = [&rng, displacement, this](auto& atom)
        {
            Pos3D position = atom.get_position();

            const auto random =
                linalg::Vec3D{
                    rng.getUniformRealDistribution(-displacement, displacement),
                    rng.getUniformRealDistribution(-displacement, displacement),
                    rng.getUniformRealDistribution(-displacement, displacement)
                } *
                Pos3D::value_type::unit;

            position += random;

            applyPBC(position);

            atom.set_position(position);
        };

        std::ranges::for_each(_atoms, displacePositions);
    }

    /**
     * @brief update old positions of all atoms
     *
     */
    void SimulationBox::updateOldPositions()
    {
        auto updateOldPosition = [](auto& atom) { atom.updateOldPosition(); };

        std::ranges::for_each(_atoms, updateOldPosition);
    }

    /**
     * @brief update old velocities of all atoms
     *
     */
    void SimulationBox::updateOldVelocities()
    {
        auto updateOldVelocity = [](auto& atom) { atom.updateOldVelocity(); };

        std::ranges::for_each(_atoms, updateOldVelocity);
    }

    /**
     * @brief update old forces of all atoms
     *
     */
    void SimulationBox::updateOldForces()
    {
        auto updateOldForce = [](auto& atom) { atom.updateOldForce(); };

        std::ranges::for_each(_atoms, updateOldForce);
    }

    /**
     * @brief reset all forces of all atoms, i.e. forces, inner forces and outer
     * forces
     *
     */
    void SimulationBox::resetAllForces()
    {
        auto resetForces = [](auto& atom)
        {
            atom.set_force(Force3D::zero());
            atom.set_forceInner(Force3D::zero());
            atom.set_forceOuter(Force3D::zero());
        };

        std::ranges::for_each(_atoms, resetForces);
    }

    /**
     * @brief reset forces of all atoms
     *
     */
    void SimulationBox::resetForces()
    {
        auto resetForces = [](auto& atom) { atom.set_force(Force3D::zero()); };

        std::ranges::for_each(_atoms, resetForces);
    }

    /**
     * @brief reset inner forces of all atoms
     *
     */
    void SimulationBox::resetForcesInner()
    {
        auto resetForces = [](auto& atom)
        { atom.set_forceInner(Force3D::zero()); };

        std::ranges::for_each(_atoms, resetForces);
    }

    /**
     * @brief reset outer forces of all atoms
     *
     */
    void SimulationBox::resetForcesOuter()
    {
        auto resetForces = [](auto& atom)
        { atom.set_forceOuter(Force3D::zero()); };

        std::ranges::for_each(_atoms, resetForces);
    }

    /**
     * @brief reset qmCharges of all atoms
     *
     */
    void SimulationBox::resetQMCharges()
    {
        auto reset = [](auto& atom) { atom.resetQMCharge(); };

        std::ranges::for_each(_atoms, reset);
    }

    /**
     * @brief Remove net force from the QM atoms
     *
     * @details Computes the total force on the QM atoms, distributes the
     * opposite mean force equally to the QM atoms, and thereby enforces zero
     * total QM force. MM atoms are not touched.
     */
    void SimulationBox::removeNetForce()
    {
        const auto nAtoms = getNumberOfActiveAtoms();

        if (nAtoms == 0)
            return;

        Force3D totalForce = Force::zero();

        for (const auto& atom : getActiveAtoms())
            totalForce += atom.get_force();

        const auto correctionForce = -totalForce / static_cast<double>(nAtoms);

        for (auto& atom : getActiveAtoms()) atom.add_force(correctionForce);
    }

    /**
     * @brief flattens positions of each atom into a single vector of Pos
     *
     * @return std::vector<Pos>
     */
    std::vector<Pos> SimulationBox::flattenPositions() const
    {
        std::vector<Pos> positions;

        auto addPositions = [&positions](auto& atom)
        {
            const auto& pos = atom.get_position();

            positions.push_back(pos[0]);
            positions.push_back(pos[1]);
            positions.push_back(pos[2]);
        };

        std::ranges::for_each(_atoms, addPositions);

        return positions;
    }

    /**
     * @brief flattens forces of each atom into a single vector of doubles
     *
     * @return std::vector<Force>
     */
    std::vector<Force> SimulationBox::flattenForces() const
    {
        std::vector<Force> forces;

        auto addForces = [&forces](auto& atom)
        {
            const auto& force = atom.get_force();

            forces.push_back(force[0]);
            forces.push_back(force[1]);
            forces.push_back(force[2]);
        };

        std::ranges::for_each(_atoms, addForces);

        return forces;
    }

    /**
     * @brief flattens velocities of each atom into a single vector of Vels
     *
     * @return std::vector<Vel>
     */
    std::vector<Vel> SimulationBox::flattenVelocities() const
    {
        std::vector<Vel> velocities;

        auto addVelocities = [&velocities](auto& atom)
        {
            const auto& velocity = atom.get_velocity();

            velocities.push_back(velocity[0]);
            velocities.push_back(velocity[1]);
            velocities.push_back(velocity[2]);
        };

        std::ranges::for_each(_atoms, addVelocities);

        return velocities;
    }

    /**
     * @brief de-flattens velocities of each atom from a single vector of
     * Vel
     *
     * @param velocities
     */
    void SimulationBox::deFlattenVelocities(const std::vector<Vel>& velocities)
    {
        size_t index = 0;

        auto setVelocities = [&velocities, &index](auto& atom)
        {
            Vel3D velocity;

            velocity[0] = velocities[index++];
            velocity[1] = velocities[index++];
            velocity[2] = velocities[index++];

            atom.set_velocity(velocity);
        };

        std::ranges::for_each(_atoms, setVelocities);
    }

    void SimulationBox::addMolecule(const MoleculeAtomsPair& moleculeAtomsPair)
    {
        const auto first  = GlobalAtomIndex(_atoms.size());
        const auto nAtoms = moleculeAtomsPair.atoms.size();

        std::ranges::move(moleculeAtomsPair.atoms, std::back_inserter(_atoms));

        Molecule molecule =
            moleculeAtomsPair.molecule.reconstruct(first, nAtoms);
        _molecules.push_back(std::move(molecule));
    }

}   // namespace molsys
