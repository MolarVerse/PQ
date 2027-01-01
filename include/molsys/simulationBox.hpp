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

#ifndef MOLSYS__SIMULATION_BOX_HPP
#define MOLSYS__SIMULATION_BOX_HPP

#include <memory>
#include <mstd/utils/members.hpp>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "atom.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "simulationBoxView.hpp"
#include "strongTypes.hpp"
#include "units/temperature.hpp"
#include "units/unit_types.hpp"

class GeneralSettings;

/**
 * @namespace molsys
 *
 * @brief contains class:
 *  SimulationBox
 *  Box
 *  CellList
 *  Cell
 *  Molecule
 *
 */
namespace molsys
{

    /**
     * @struct MoleculeAtomsPair
     *
     * @brief A simple structure to hold a molecule and its associated atoms
     */
    struct MoleculeAtomsPair
    {
        Molecule          molecule;
        std::vector<Atom> atoms;
    };

    /**
     * @class SimulationBox
     *
     * @brief
     *
     *  contains all particles and the simulation box
     *
     * @details
     *
     *  The SimulationBox class contains all particles and the simulation box.
     *  The atoms positions, velocities and forces are stored in the
     * SimulationBox class. Additional molecular information is also stored in
     * the SimulationBox class.
     *
     */
    class SimulationBox : public SimulationBoxView<SimulationBox>
    {
        friend class SimulationBoxView<SimulationBox>;

       private:
        std::optional<MolType> _waterType;
        std::optional<MolType> _ammoniaType;

        size_t _degreesOfFreedom = 0;

        Mass    _totalMass   = Mass::zero();
        Charge  _totalCharge = Charge::zero();
        Density _density     = Density::zero();

        std::shared_ptr<Box> _box;
        bool                 _boxSetViaStartFile = false;

        Pos3D                     _centerOfMass = {Pos::zero()};
        std::vector<Atom>         _atoms;
        std::vector<Molecule>     _molecules;
        std::vector<MoleculeType> _moleculeTypes;

        // cumulative number of atoms per molecule (0, n0, n0 + n1, ...), only
        // filled between buildAtomIndexLookup() and clearAtomIndexLookup()
        std::vector<GlobalAtomIndex> _atomIndexOffsets;

        std::vector<ExtVdwType> _externalGlobalVdwTypes;
        std::unordered_map<ExtVdwType, VdwType>
            _externalToInternalGlobalVDWTypes;

       public:
        SimulationBox();

        void checkCoulRadiusCutoff(
            const ExceptionType&,
            const Distance& coulombRadiusCutoff
        ) const;
        void setupExternalToInternalGlobalVdwTypesMap();

        void calculateDegreesOfFreedom();
        void calculateTotalMass();
        void calculateCenterOfMass();
        void calculateCenterOfMassMolecules();
        void calculateDensity();

        void unwrapActiveMolecules();

        void updateOldPositions();
        void updateOldVelocities();
        void updateOldForces();

        void resetAllForces();
        void resetForces();
        void resetForcesInner();
        void resetForcesOuter();
        void resetQMCharges();
        void removeNetForce();

        void setPartialChargesOfMoleculesFromMoleculeTypes();
        void initPositions(
            double                 displacement,
            const GeneralSettings& generalSettings
        );

        [[nodiscard]] Temperature calculateTemperature();
        [[nodiscard]] Force       calculateTotalForce() const;
        [[nodiscard]] Force3D     calculateTotalForceVector() const;
        [[nodiscard]] Force       calculateRMSForce() const;
        [[nodiscard]] Force       calculateMaxForce() const;
        [[nodiscard]] Force       calculateRMSForceOld() const;
        [[nodiscard]] Force       calculateMaxForceOld() const;
        [[nodiscard]] Momentum3D  calculateMomentum();
        [[nodiscard]]
        AngularMomentum3D   calculateAngularMomentum(const Momentum3D&);
        [[nodiscard]] Pos3D calcBoxDimFromDensity() const;
        [[nodiscard]] Pos3D calcShiftVector(const Pos3D& position) const;
        [[nodiscard]] Pos3D calcMinimumImageShift(const Pos3D& vec) const;
        [[nodiscard]] int   calcActiveMolCharge() const;

        [[nodiscard]]
        bool moleculeTypeExists(MolType moleculeType) const;
        [[nodiscard]]
        std::optional<ConstMolView> findMolecule(MolType moleculeType) const;
        [[nodiscard]]
        const MoleculeType& findMoleculeType(MolType molType) const;
        [[nodiscard]]
        MoleculeType& findMoleculeType(MolType molType);
        [[nodiscard]]
        std::vector<MoleculeType> findNecessaryMoleculeTypes() const;
        [[nodiscard]]
        std::optional<MolType> findMoleculeTypeByString(
            const std::string& moleculeType
        ) const;
        [[nodiscard]]
        std::pair<MolView, MolecularAtomIndex> findMoleculeByGlobalAtomIndex(
            GlobalAtomIndex atomIndex
        );
        void buildAtomIndexLookup();
        void clearAtomIndexLookup();
        void clearAtoms();

        [[nodiscard]] std::vector<Pos>   flattenPositions() const;
        [[nodiscard]] std::vector<Force> flattenForces() const;
        [[nodiscard]] std::vector<Vel>   flattenVelocities() const;

        void deFlattenVelocities(const std::vector<Vel>& velocities);

#ifdef WITH_MPI
        [[nodiscard]] std::vector<Charge> flattenPartialCharges() const;

        void deFlattenPositions(const std::vector<Pos>& positions);
        void deFlattenForces(const std::vector<Force>& forces);
#endif

        [[nodiscard]] size_t getNumberOfMolecules() const;
        [[nodiscard]] size_t getNumberOfAtoms() const;
        [[nodiscard]] size_t getNumberOfActiveAtoms() const;

        void setupForcedCoreMolecules(const std::vector<int>& moleculeIndices);
        void setupForcedLayerMolecules(const std::vector<int>& moleculeIndices);
        void setupForcedOuterMolecules(const std::vector<int>& moleculeIndices);

        [[nodiscard]] std::vector<Force> getAtomicScalarForces() const;
        [[nodiscard]] std::vector<Force> getAtomicScalarForcesOld() const;

        [[nodiscard]] std::vector<Pos3D>      getPositions() const;
        [[nodiscard]] std::vector<Vel3D>      getVelocities() const;
        [[nodiscard]] std::vector<Force3D>    getForces() const;
        [[nodiscard]] std::vector<AtomNumber> getAtomicNumbers() const;
        [[nodiscard]] std::set<std::string>   getUniqueActiveAtomNames() const;
        [[nodiscard]]
        std::vector<double> getFlattenedActiveAtomPositionsInAngstrom() const;

        template <typename T>
        void setBox(const T& box, bool boxSetViaStartFile);

        void applyPBC(Pos3D& position) const;
        void scaleBox(const QuantityTensor3D& scalingTensor);

        [[nodiscard]] Volume getVolume() const;
        [[nodiscard]] Pos    getMinimalBoxDimension() const;

        [[nodiscard]] const Pos3D&   getBoxDimensions() const;
        [[nodiscard]] const Angle3D& getBoxAngles() const;

        void addMolecule(const MoleculeAtomsPair& molecule);

        ADDER(_moleculeTypes);

        CONST_GETTER_SETTER(_waterType);
        CONST_GETTER_SETTER(_ammoniaType);
        CONST_GETTER_SETTER(_degreesOfFreedom);
        CONST_GETTER_SETTER(_totalMass);
        CONST_GETTER_SETTER(_totalCharge);
        CONST_GETTER_SETTER(_density);
        CONST_GETTER(_centerOfMass);
        CONST_GETTER(_externalGlobalVdwTypes);
        CONST_GETTER(_externalToInternalGlobalVDWTypes);
        CONST_GETTER(_boxSetViaStartFile);

        GETTER(_atoms);
        GETTER(_box);
        GETTER(_moleculeTypes);

        GETTER_INDEX(_atoms, GlobalAtomIndex);
        GETTER_INDEX(_moleculeTypes, MolTypeIndex);

       private:
        INTERNAL_GETTER(_molecules);
        INTERNAL_GETTER_INDEX(_molecules, MoleculeIndex);
    };

}   // namespace molsys

#ifndef MOLSYS__SIMULATION_BOX_TPP
#include "simulationBox.tpp"   // IWYU pragma: export
#endif

#endif   // MOLSYS__SIMULATION_BOX_HPP
