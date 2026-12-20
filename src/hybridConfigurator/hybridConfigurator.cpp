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

#include "hybridConfigurator.hpp"

#include <limits>
#include <unordered_set>

#include "atom.hpp"
#include "exceptions.hpp"
#include "hybridSettings.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"

namespace configurator
{

    /**
     * @brief Construct a new Hybrid Configurator object
     *
     * @param hybridSettings The settings for the hybrid configurator
     */
    HybridConfigurator::HybridConfigurator(const HybridSettings& hybridSettings)
        : _hybridSettings(hybridSettings)
    {
    }

    /**
     * @brief Calculate the center of mass of the inner region center atoms
     *
     * @param simulationBox The simulation box containing all atoms
     *
     * @details This function calculates the mass-weighted center of the
     * atoms specified by the inner region center atom indices. The calculated
     * center is stored as the inner region center for the hybrid calculation.
     *
     * @throw HybridConfiguratorException if no center atoms are specified
     * (empty indices list)
     */
    void HybridConfigurator::calculateInnerRegionCenter(
        molsys::SimulationBox& simulationBox
    )
    {
        const auto& indices = _hybridSettings->get_innerRegionCenter();

        if (indices.empty())
        {
            throw exc::HybridConfiguratorException(
                "Cannot calculate inner region center: no center atoms "
                "specified"
            );
        }

        PosMass3D center{PosMass::zero()};
        Mass      total_mass{Mass::zero()};

        const auto positionAtom1 =
            simulationBox.get_atoms(indices.at(0)).get_position();

        for (const auto index : indices)
        {
            const auto& atom     = simulationBox.get_atoms(index);
            const auto  mass     = atom.get_mass();
            const auto  position = atom.get_position();
            const auto  deltaPos = position - positionAtom1;

            center +=
                mass * (position - simulationBox.calcShiftVector(deltaPos));
            total_mass += mass;
        }

        const auto com     = center / total_mass;
        _innerRegionCenter = com - simulationBox.calcShiftVector(com);
    }   // TODO(ape): https://github.com/MolarVerse/PQ/issues/196

    /**
     * @brief Shift all atoms so that the inner region center is at the origin
     *
     * @param simulationBox The simulation box containing all atoms to be
     * shifted
     *
     * @details This function translates all atoms in the simulation box by
     * subtracting the inner region center position from each atom's
     * coordinates. After shifting, periodic boundary conditions are applied to
     * ensure atoms remain within the simulation box bounds.
     *
     * @note The inner region center must be calculated before calling this
     * function
     */
    void HybridConfigurator::shiftAtomsToInnerRegionCenter(
        molsys::SimulationBox& simulationBox
    )
    {
        for (auto& atom : simulationBox.getAtomsNew())
        {
            auto position = atom.get_position() - _innerRegionCenter;
            simulationBox.applyPBC(position);
            atom.set_position(position);
        }

        simulationBox.calculateCenterOfMassMolecules();
    }

    /**
     * @brief Shift all atoms back to their original positions before centering
     *
     * @param simulationBox The simulation box containing all atoms to be
     * shifted back
     *
     * @details This function reverses the translation applied by
     *          shiftAtomsToInnerRegionCenter() by adding the inner region
     * center position back to each atom's coordinates. After shifting, periodic
     *          boundary conditions are applied to ensure atoms remain within
     * the simulation box bounds.
     *
     * @note This function should be called after
     * shiftAtomsToInnerRegionCenter() to restore the original atomic positions
     */
    void HybridConfigurator::shiftAtomsBackToInitialPositions(
        molsys::SimulationBox& simulationBox
    )
    {
        for (auto& atom : simulationBox.getAtomsNew())
        {
            auto position = atom.get_position() + _innerRegionCenter;
            simulationBox.applyPBC(position);
            atom.set_position(position);
        }

        simulationBox.calculateCenterOfMassMolecules();
    }

    /**
     * @brief Assign hybrid zones to all molecules based on their distance from
     * the inner region center
     *
     * @param simulationBox The simulation box containing molecules to be
     * assigned to zones
     *
     * @details This function assigns each molecule in the simulation box to one
     * of four hybrid zones based on the distance of the molecule's center of
     * mass from the inner region center:
     *
     * - **CORE**: Distance ≤ core radius
     * - **LAYER**: core radius < distance ≤ (layer radius - smoothing region
     * thickness)
     * - **SMOOTHING**: (layer radius - smoothing region thickness) < distance ≤
     * layer radius
     * - **POINT_CHARGE** layer radius < distance ≤ (layer radius +
     * pointChargeThickness)
     * - **OUTER**: Distance > layer radius + pointChargeThickness
     *
     * The function calculates the center of mass for each molecule and
     * determines its zone assignment using the hybrid settings parameters (core
     * radius, layer radius, smoothing region thickness and point charge
     * thickness).
     *
     * @note The inner region center should be set to the origin (via
     *       shiftAtomsToInnerRegionCenter) before calling this function for
     *       accurate distance calculations
     */
    void HybridConfigurator::assignHybridZones(
        molsys::SimulationBox& simulationBox
    ) const
    {
        const auto coreRadius  = _hybridSettings->get_coreRadius();
        const auto layerRadius = _hybridSettings->get_layerRadius();
        const auto smoothingRegionThickness =
            _hybridSettings->get_smoothingRegionThickness();
        const auto pointChargeThickness =
            _hybridSettings->get_pointChargeThickness();
        const auto coreEpsilon = std::numeric_limits<Pos>::epsilon();
        const bool coreEnabled = coreRadius > coreEpsilon;

        _molChangedZone = false;

        // Helper lambda to set zone and track changes
        auto setZone = [](auto& mol, auto newZone)
        {
            if (mol.get_molInfo()->get_hybridZone() != newZone)
            {
                _molChangedZone = true;
                mol.get_molInfo()->set_hybridZone(newZone);
            }
        };

        for (auto mol : simulationBox.getMolViews())
        {
            mol.get_molInfo()->calculateCenterOfMass(*simulationBox.get_box());

            if (mol.get_molInfo()->get_isForcedCore())
            {
                setZone(mol, molsys::HybridZone::CORE);
                continue;
            }

            if (mol.get_molInfo()->get_isForcedLayer())
            {
                setZone(mol, molsys::HybridZone::LAYER);
                continue;
            }

            const auto com = norm(mol.get_molInfo()->get_centerOfMass());

            if (mol.get_molInfo()->get_isForcedOuter())
            {
                if (com <= layerRadius + pointChargeThickness)
                    setZone(mol, molsys::HybridZone::POINT_CHARGE);
                else
                    setZone(mol, molsys::HybridZone::OUTER);

                continue;
            }

            if (coreEnabled && com <= coreRadius)
                setZone(mol, molsys::HybridZone::CORE);
            else if (com <= (layerRadius - smoothingRegionThickness))
                setZone(mol, molsys::HybridZone::LAYER);
            else if (com <= layerRadius)
                setZone(mol, molsys::HybridZone::SMOOTHING);
            else if (com <= layerRadius + pointChargeThickness)
                setZone(mol, molsys::HybridZone::POINT_CHARGE);
            else
                setZone(mol, molsys::HybridZone::OUTER);
        }
    }

    /**
     * @brief Activate all molecules in the simulation box
     *
     * @param simulationBox The simulation box containing molecules to be
     * activated
     *
     * @details This function activates all molecules regardless of their hybrid
     * zone assignment. This is typically used to reset the activation state
     * before applying selective activation/deactivation patterns.
     */
    void HybridConfigurator::activateMolecules(
        molsys::SimulationBox& simulationBox
    )
    {
        for (auto mol : simulationBox.getMolViews())
            mol.get_molInfo()->activateMolecule();
    }

    /**
     * @brief Deactivate molecules in the outer regions (POINT_CHARGE, OUTER)
     *
     * @param simulationBox The simulation box containing molecules to be
     * deactivated
     *
     * @details This function deactivates molecules in the outer hybrid zones:
     * POINT_CHARGE and OUTER regions. This is typically used during inner
     * region calculations where only the inner molecules should be active.
     */
    void HybridConfigurator::deactivateOuterMolecules(

        molsys::SimulationBox& simulationBox

    )
    {
        for (auto mol : simulationBox.getMolViews())
        {
            const auto zone = mol.get_molInfo()->get_hybridZone();

            if (zone == molsys::HybridZone::POINT_CHARGE ||
                zone == molsys::HybridZone::OUTER)
                mol.get_molInfo()->deactivateMolecule();
        }
    }

    /**
     * @brief Activate molecules within hybrid zone SMOOTHING
     *
     * @param simulationBox The simulation box containing the molecules
     */
    void HybridConfigurator::activateSmoothingMolecules(
        molsys::SimulationBox& simulationBox
    )
    {
        for (auto mol :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::SMOOTHING))
            mol.get_molInfo()->activateMolecule();
    }

    /**
     * @brief Deactivate specific smoothing molecules by their indices
     *
     * @param inactiveMolecules Set of smoothing molecule indices (0-based
     * within smoothing zone) to be deactivated
     * @param simulationBox The simulation box containing the molecules
     *
     * @details This function deactivates only the smoothing molecules specified
     * in the inactiveMolecules set. The indices refer to the position within
     * the smoothing zone, not the global molecule index.
     */
    void HybridConfigurator::deactivateSmoothingMolecules(
        const std::unordered_set<size_t>& inactiveMolecules,
        molsys::SimulationBox&            simulationBox
    )
    {
        size_t count{0};
        for (auto mol :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::SMOOTHING))
        {
            if (inactiveMolecules.contains(count))
                mol.get_molInfo()->deactivateMolecule();

            ++count;
        }
    }

    /**
     * @brief Toggle the activation state of all molecules in the simulation box
     *
     * @param simulationBox The simulation box containing molecules with their
     * activation state to be toggled
     *
     * @details This function toggles the activation state of each molecule in
     * the simulation box: active molecules are deactivated and inactive
     * molecules are activated. This operation is performed regardless of the
     * molecules' hybrid zone assignments and is useful for implementing
     * complementary calculations.
     */
    void HybridConfigurator::toggleMoleculeActivation(
        molsys::SimulationBox& simulationBox
    )
    {
        for (auto mol : simulationBox.getMolViews())
        {
            if (mol.get_molInfo()->get_isActive())
                mol.get_molInfo()->deactivateMolecule();
            else
                mol.get_molInfo()->activateMolecule();
        }
    }

    /**
     * @brief Calculate smoothing factors for molecules in the smoothing region
     *
     * This function computes and assigns a smoothing factor to each molecule in
     * the smoothing region of the simulation box. The smoothing factor is
     * calculated based on the molecule's center of mass distance from the layer
     * radius, normalized by the smoothing region thickness. The formula used
     * ensures a smooth transition of the factor within the region.
     *
     * @param simulationBox Simulation box containing the molecules
     *
     * @throw HybridConfiguratorException if a molecule is outside the smoothing
     * region
     */
    void HybridConfigurator::calculateSmoothingFactors(
        molsys::SimulationBox& simulationBox
    ) const
    {
        const auto layer     = _hybridSettings->get_layerRadius();
        const auto thickness = _hybridSettings->get_smoothingRegionThickness();

        for (auto mol :
             simulationBox.getMolViewsInsideZone(molsys::HybridZone::SMOOTHING))
        {
            mol.get_molInfo()->calculateCenterOfMass(*simulationBox.get_box());
            const auto com = norm(mol.get_molInfo()->get_centerOfMass());

            auto distanceFactor = (com - (layer - thickness)) / thickness;

            if (distanceFactor < 0.0 || distanceFactor > 1)
            {
                throw exc::HybridConfiguratorException(
                    "Cannot calculate smoothing factor for molecule outside "
                    "the "
                    "smoothing region"
                );
            }

            distanceFactor       = distanceFactor - 0.5;
            const auto dfSquared = distanceFactor * distanceFactor;
            const auto smF       = (distanceFactor *
                              (dfSquared * (-6.0 * dfSquared + 5.0) - 1.875)) +
                             0.5;

            mol.get_molInfo()->set_smoothingFactor(smF);
        }
    }

    /********************************
     * standard getters and setters *
     ********************************/

    /**
     * @brief get the inner region center coordinates
     *
     * @return Pos3D innerRegionCenter
     */
    const Pos3D& HybridConfigurator::getInnerRegionCenter() const
    {
        return _innerRegionCenter;
    }

    /** @brief get if any molecule changed its hybrid zone since last
     * assignation
     *
     * @return bool molChangedZone
     */
    bool HybridConfigurator::getMoleculeChangedZone()
    {
        return _molChangedZone;
    }

    /** @brief Set the hybrid-zone change flag used to reset QM references. */
    void HybridConfigurator::_setMoleculeChangedZone(bool changed)
    {
        _molChangedZone = changed;
    }

}   // namespace configurator
