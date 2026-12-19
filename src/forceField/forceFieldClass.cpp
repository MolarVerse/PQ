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

#include "forceFieldClass.hpp"

#include <algorithm>
#include <format>

#include "dihedralType.hpp"
#include "exceptions.hpp"
#include "hybridSettings.hpp"
#include "nonCoulombPotential.hpp"

namespace ff
{
    /**
     * @brief Construct a new Force Field object with the given hybrid settings.
     *
     * @param hybridSettings Hybrid settings to be used by the force field.
     */
    ForceField::ForceField(const HybridSettings &hybridSettings)
        : _hybridSettings(hybridSettings)
    {
    }

    /**
     * @brief clones the force field
     *
     * @return std::shared_ptr<ForceField>
     */
    std::shared_ptr<ForceField> ForceField::clone() const
    {
        return std::make_shared<ForceField>(*this);
    }

    /**
     * @brief find bond type by id
     *
     * @param id
     * @return const BondType&
     *
     * @throws exc::TopologyException if bond type with id not found
     */
    const BondType &ForceField::findBondTypeById(BondId id) const
    {
        auto isBondId = [id](const BondType &bondType)
        { return bondType.getId() == id; };

        const auto bondType = std::ranges::find_if(_bondTypes, isBondId);

        if (bondType != _bondTypes.end())
            return *bondType;

        throw exc::TopologyException(
            std::format("Bond type with id {} not found.", id.toString())
        );
    }

    /**
     * @brief find angle type by id
     *
     * @param id
     * @return const AngleType&
     *
     * @throws exc::TopologyException if angle type with id not found
     */
    const AngleType &ForceField::findAngleTypeById(AngleId id) const
    {
        auto isAngleId = [id](const AngleType &angleType)
        { return angleType.getId() == id; };

        const auto angleType = std::ranges::find_if(_angleTypes, isAngleId);

        if (angleType != _angleTypes.end())
            return *angleType;

        throw exc::TopologyException(
            std::format("Angle type with id {} not found.", id.toString())
        );
    }

    /**
     * @brief find dihedral type by id
     *
     * @param id
     * @return const DihedralType&
     *
     * @throws exc::TopologyException if dihedral type with id not found
     */
    const DihedralType &ForceField::findDihedralTypeById(DihedralId id) const
    {
        auto isDihedralId = [id](const DihedralType &dihedralType)
        { return dihedralType.getId() == id; };

        const auto &dihedrals   = _dihedralTypes;
        const auto dihedralType = std::ranges::find_if(dihedrals, isDihedralId);

        if (dihedralType != dihedrals.end())
            return *dihedralType;

        throw exc::TopologyException(
            std::format("Dihedral type with id {} not found.", id.toString())
        );
    }

    /**
     * @brief find improper dihedral type by id
     *
     * @param id
     * @return const DihedralType&
     *
     * @throws exc::TopologyException if improper dihedral type with id
     * not found
     */
    const DihedralType &ForceField::findImproperTypeById(DihedralId id) const
    {
        auto isImproperId = [id](const DihedralType &dihedralType)
        { return dihedralType.getId() == id; };

        const auto &impropers   = _improperDihedralTypes;
        const auto dihedralType = std::ranges::find_if(impropers, isImproperId);

        if (dihedralType != impropers.end())
            return *dihedralType;

        throw exc::TopologyException(
            std::format(
                "Improper dihedral type with id {} not found.",
                id.toString()
            )
        );
    }

    /**
     * @brief find j-coupling type by id
     *
     * @param id
     * @return const JCouplingType&
     *
     * @throws exc::TopologyException if j-coupling type with id not
     * found
     */
    const JCouplingType &ForceField::findJCouplingTypeById(size_t id) const
    {
        auto isJCouplingId = [id](const JCouplingType &jCouplingType)
        { return jCouplingType.getId() == id; };

        const auto jCouplingType =
            std::ranges::find_if(_jCouplingTypes, isJCouplingId);

        if (jCouplingType != _jCouplingTypes.end())
            return *jCouplingType;

        throw exc::TopologyException(
            std::format("J-coupling type with id {} not found.", id)
        );
    }

    /**
     * @brief calculates all bonded interactions for:
     * 1) bonds
     * 2) angles
     * 3) dihedrals
     * 4) improper dihedrals
     *
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings the settings for the potential calculations
     */
    void ForceField::calculateBondedInteractions(
        const molsys::SimulationBox    &simulationBox,
        physicalData::PhysicalData     &physicalData,
        const PotentialSettings        &potentialSettings,
        const pot::NonCoulombPotential &nonCoulombPot,
        const pot::CoulombPotential    &coulombPot
    )
    {
        calculateBondInteractions(
            simulationBox,
            physicalData,
            potentialSettings,
            nonCoulombPot,
            coulombPot
        );
        calculateAngleInteractions(
            simulationBox,
            physicalData,
            potentialSettings,
            nonCoulombPot,
            coulombPot
        );
        calculateDihedralInteractions(
            simulationBox,
            physicalData,
            potentialSettings,
            nonCoulombPot,
            coulombPot
        );
        calculateImproperDihedralInteractions(
            simulationBox,
            physicalData,
            potentialSettings,
            nonCoulombPot,
            coulombPot
        );
    }

    /**
     * @brief calculates all bond interactions
     *
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings the settings for the potential calculations
     */
    void ForceField::calculateBondInteractions(
        const molsys::SimulationBox    &simulationBox,
        physicalData::PhysicalData     &physicalData,
        const PotentialSettings        &potentialSettings,
        const pot::NonCoulombPotential &nonCoulombPot,
        const pot::CoulombPotential    &coulombPot
    )
    {
        auto calculateBondInteraction = [&simulationBox,
                                         &physicalData,
                                         &potentialSettings,
                                         &nonCoulombPot,
                                         &coulombPot,
                                         this](auto &bond)
        {
            bond.calculateEnergyAndForces(
                simulationBox,
                physicalData,
                coulombPot,
                nonCoulombPot,
                _hybridSettings->get_smoothing(),
                potentialSettings
            );
        };

        std::ranges::for_each(_bonds, calculateBondInteraction);
    }

    /**
     * @brief calculates all angle interactions
     *
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings the settings for the potential calculations
     */
    void ForceField::calculateAngleInteractions(
        const molsys::SimulationBox    &simulationBox,
        physicalData::PhysicalData     &physicalData,
        const PotentialSettings        &potentialSettings,
        const pot::NonCoulombPotential &nonCoulombPot,
        const pot::CoulombPotential    &coulombPot
    )
    {
        auto calculateAngleInteraction = [&simulationBox,
                                          &physicalData,
                                          &potentialSettings,
                                          &nonCoulombPot,
                                          &coulombPot,
                                          this](auto &angle)
        {
            angle.calculateEnergyAndForces(
                simulationBox,
                physicalData,
                coulombPot,
                nonCoulombPot,
                _hybridSettings->get_smoothing(),
                potentialSettings
            );
        };
        std::ranges::for_each(_angles, calculateAngleInteraction);
    }

    /**
     * @brief calculates all dihedral interactions
     *
     * @details set parameter isImproperDihedral to false
     *
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings the settings for the potential calculations
     */
    void ForceField::calculateDihedralInteractions(
        const molsys::SimulationBox    &simulationBox,
        physicalData::PhysicalData     &physicalData,
        const PotentialSettings        &potentialSettings,
        const pot::NonCoulombPotential &nonCoulombPot,
        const pot::CoulombPotential    &coulombPot
    )
    {
        auto calculateDihedralInteraction = [&simulationBox,
                                             &physicalData,
                                             &potentialSettings,
                                             &nonCoulombPot,
                                             &coulombPot,
                                             this](auto &dihedral)
        {
            dihedral.calculateEnergyAndForces(
                simulationBox,
                physicalData,
                false,
                coulombPot,
                nonCoulombPot,
                _hybridSettings->get_smoothing(),
                potentialSettings
            );
        };

        std::ranges::for_each(_dihedrals, calculateDihedralInteraction);
    }

    /**
     * @brief calculates all improper dihedral interactions
     *
     * @details set parameter isImproperDihedral to true
     *
     * @param simulationBox
     * @param physicalData
     * @param potentialSettings the settings for the potential calculations
     */
    void ForceField::calculateImproperDihedralInteractions(
        const molsys::SimulationBox    &simulationBox,
        physicalData::PhysicalData     &physicalData,
        const PotentialSettings        &potentialSettings,
        const pot::NonCoulombPotential &nonCoulombPot,
        const pot::CoulombPotential    &coulombPot
    )
    {
        auto calculateImproperDihedralInteraction = [&simulationBox,
                                                     &physicalData,
                                                     &potentialSettings,
                                                     &nonCoulombPot,
                                                     &coulombPot,
                                                     this](auto &dihedral)
        {
            dihedral.calculateEnergyAndForces(
                simulationBox,
                physicalData,
                true,
                coulombPot,
                nonCoulombPot,
                _hybridSettings->get_smoothing(),
                potentialSettings
            );
        };

        std::ranges::for_each(
            _improperDihedrals,
            calculateImproperDihedralInteraction
        );
    }

    /**
     * @brief calculates all j-coupling interactions
     *
     */
    void ForceField::calculateJCouplingInteractions(
        const molsys::SimulationBox & /*simulationBox*/,
        physicalData::PhysicalData & /*physicalData*/,
        const PotentialSettings & /*potentialSettings*/,
        const pot::NonCoulombPotential & /*nonCoulombPot*/,
        const pot::CoulombPotential & /*coulombPot*/
    )
    {
        if (!_jCouplings.empty())
            throw exc::UserInputException(
                "JCoupling interactions are not implemented yet."
            );

        // auto calculateJCouplingInteraction =
        //     [&box, &physicalData, this](auto &jCoupling)
        // {
        //     jCoupling.calculateEnergyAndForces(
        //         box,
        //         physicalData,
        //         *_coulombPotential,
        //         *_nonCoulombPot
        //     );
        // };

        // std::ranges::for_each(_jCouplings, calculateJCouplingInteraction);
    }

    /***********************************
     *                                 *
     * standard add ForceField Objects *
     *                                 *
     ***********************************/

    /**
     * @brief add bond to force field
     *
     * @param bond
     */
    void ForceField::addBond(const BondForceField &bond)
    {
        _bonds.push_back(bond);
    }

    /**
     * @brief add angle to force field
     *
     * @param angle
     */
    void ForceField::addAngle(const AngleForceField &angle)
    {
        _angles.push_back(angle);
    }

    /**
     * @brief add dihedral to force field
     *
     * @param dihedral
     */
    void ForceField::addDihedral(const DihedralForceField &dihedral)
    {
        _dihedrals.push_back(dihedral);
    }

    /**
     * @brief add improper dihedral to force field
     *
     * @param improperDihedral
     */
    void ForceField::addImproperDihedral(
        const DihedralForceField &improperDihedral
    )
    {
        _improperDihedrals.push_back(improperDihedral);
    }

    /**
     * @brief add j-coupling to force field
     *
     * @param jCoupling
     */
    void ForceField::addJCoupling(const JCouplingForceField &jCoupling)
    {
        _jCouplings.push_back(jCoupling);
    }

    /***************************************
     *                                     *
     * standard add ForceFieldType objects *
     *                                     *
     ***************************************/

    /**
     * @brief add bond type
     *
     * @param bondType
     */
    void ForceField::addBondType(const BondType &bondType)
    {
        _bondTypes.push_back(bondType);
    }

    /**
     * @brief add angle type
     *
     * @param angleType
     */
    void ForceField::addAngleType(const AngleType &angleType)
    {
        _angleTypes.push_back(angleType);
    }

    /**
     * @brief add dihedral type
     *
     * @param dihedralType
     */
    void ForceField::addDihedralType(const DihedralType &dihedralType)
    {
        _dihedralTypes.push_back(dihedralType);
    }

    /**
     * @brief add improper dihedral type
     *
     * @param improperType
     */
    void ForceField::addImproperDihedralType(const DihedralType &improperType)
    {
        _improperDihedralTypes.push_back(improperType);
    }

    /**
     * @brief add j-coupling type
     *
     * @param jCouplingType
     */
    void ForceField::addJCouplingType(const JCouplingType &jCouplingType)
    {
        _jCouplingTypes.push_back(jCouplingType);
    }

    /**************************
     *                        *
     * standard clear methods *
     *                        *
     **************************/

    /**
     * @brief clear bond types
     */
    void ForceField::clearBondTypes() { _bondTypes.clear(); }

    /**
     * @brief clear angle types
     */
    void ForceField::clearAngleTypes() { _angleTypes.clear(); }

    /**
     * @brief clear dihedral types
     */
    void ForceField::clearDihedralTypes() { _dihedralTypes.clear(); }

    /**
     * @brief clear improper dihedral types
     */
    void ForceField::clearImproperDihedralTypes()
    {
        _improperDihedralTypes.clear();
    }

    /**
     * @brief clear j-coupling types
     */
    void ForceField::clearJCouplingTypes() { _jCouplingTypes.clear(); }

    /********************
     *                  *
     * standard getters *
     *                  *
     ********************/

    /**
     * @brief get bonds
     *
     * @return std::vector<BondForceField>&
     */
    std::vector<BondForceField> &ForceField::getBonds() { return _bonds; }

    /**
     * @brief get angles
     *
     * @return std::vector<AngleForceField>&
     */
    std::vector<AngleForceField> &ForceField::getAngles() { return _angles; }

    /**
     * @brief get dihedrals
     *
     * @return std::vector<DihedralForceField>&
     */
    std::vector<DihedralForceField> &ForceField::getDihedrals()
    {
        return _dihedrals;
    }

    /**
     * @brief get improper dihedrals
     *
     * @return std::vector<DihedralForceField>&
     */
    std::vector<DihedralForceField> &ForceField::getImproperDihedrals()
    {
        return _improperDihedrals;
    }

    /**
     * @brief get j-couplings
     *
     * @return std::vector<JCouplingForceField>&
     */
    std::vector<JCouplingForceField> &ForceField::getJCouplings()
    {
        return _jCouplings;
    }

    /**
     * @brief get bond types
     *
     * @return const std::vector<BondType>&
     */
    const std::vector<BondType> &ForceField::getBondTypes() const
    {
        return _bondTypes;
    }

    /**
     * @brief get angle types
     *
     * @return const std::vector<AngleType>&
     */
    const std::vector<AngleType> &ForceField::getAngleTypes() const
    {
        return _angleTypes;
    }

    /**
     * @brief get dihedral types
     *
     * @return const std::vector<DihedralType>&
     */
    const std::vector<DihedralType> &ForceField::getDihedralTypes() const
    {
        return _dihedralTypes;
    }

    /**
     * @brief get improper dihedral types
     *
     * @return const std::vector<DihedralType>&
     */
    const std::vector<DihedralType> &ForceField::getImproperTypes() const
    {
        return _improperDihedralTypes;
    }

    /**
     * @brief get j-coupling types
     *
     * @return const std::vector<JCouplingType>&
     */
    const std::vector<JCouplingType> &ForceField::getJCouplTypes() const
    {
        return _jCouplingTypes;
    }

}   // namespace ff
