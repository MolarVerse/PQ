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

#include "forceFieldSetup.hpp"

#include <algorithm>
#include <format>

#include "forceFieldClass.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "logOutput.hpp"
#include "settings.hpp"

namespace setup
{

    /**
     * @brief wrapper to construct ForceFieldSetup object and setup the force
     * field
     *
     * @details the setup is only performed if the force field is activated
     *
     */
    void setupForceField(const Settings &settings, ff::ForceField &forceField)
    {
        if (!settings.forceFieldSettings.isActive())
            return;

        out::LogOutput::get().writeSetup("Force Field", true);

        ForceFieldSetup forceFieldSetup(settings, forceField);
        forceFieldSetup.setup();
    }

    /**
     * @brief Construct a new Force Field Setup:: Force Field Setup object
     *
     * @param engine
     */
    ForceFieldSetup::ForceFieldSetup(
        const Settings &settings,
        ff::ForceField &forceField
    )
        : _settings(settings), _forceField(forceField)
    {
    }

    /**
     * @brief setup force field
     *
     * @details
     * 1) set nonCoulombPotential and coulombPotential in the ForceField class
     * 2) setup bonds
     * 3) setup angles
     * 4) setup dihedrals
     * 5) setup improper dihedrals
     *
     */
    void ForceFieldSetup::setup()
    {
        if (isMMActivated(_settings->generalSettings.get_jobType()))
        {
            setupBonds();
            setupAngles();
            setupDihedrals();
            setupImproperDihedrals();
        }

        writeSetupInfo();
    }

    /**
     * @brief setup all bonds for force field
     *
     * @details find bond type by id and set equilibrium bond length and force
     * constant
     *
     * @note bond types are deleted afterwards from force field
     *
     */
    void ForceFieldSetup::setupBonds()
    {
        auto addForceFieldParameters = [this](auto &bond)
        {
            const auto bondType = _forceField->findBondTypeById(bond.getType());
            bond.setParams(bondType.getParams());
        };

        std::ranges::for_each(
            _forceField->get_bonds(),
            addForceFieldParameters
        );

        _nBondTypes = _forceField->get_bondTypes().size();

        _forceField->clearBondTypes();
    }

    /**
     * @brief setup all angles for force field
     *
     * @details find angle type by id and set equilibrium angle and force
     * constant
     *
     * @note angle types are deleted afterwards from force field
     *
     */
    void ForceFieldSetup::setupAngles()
    {
        auto addForceFieldParameters = [this](auto &angle)
        {
            const auto angleType =
                _forceField->findAngleTypeById(angle.getType());
            angle.setParams(angleType.getParams());
        };

        std::ranges::for_each(
            _forceField->get_angles(),
            addForceFieldParameters
        );

        _nAngleTypes = _forceField->get_angleTypes().size();

        _forceField->clearAngleTypes();
    }

    /**
     * @brief setup all dihedrals for force field
     *
     * @details find dihedral type by id and set force constants
     *
     * @note dihedral types are deleted afterwards from force field
     *
     */
    void ForceFieldSetup::setupDihedrals()
    {
        auto addForceFieldParameters = [this](auto &dihedral)
        {
            const auto dihedralType =
                _forceField->findDihedralTypeById(dihedral.getType());
            dihedral.setParams(dihedralType.getParams());
        };

        std::ranges::for_each(
            _forceField->get_dihedrals(),
            addForceFieldParameters
        );

        _nDihedralTypes = _forceField->get_dihedralTypes().size();

        _forceField->clearDihedralTypes();
    }

    /**
     * @brief setup all improper dihedrals for force field
     *
     * @details find improper dihedral type by id and set force constants
     *
     * @note improper dihedral types are deleted afterwards from force field
     *
     */
    void ForceFieldSetup::setupImproperDihedrals()
    {
        auto addForceFieldParameters = [this](auto &improper)
        {
            const auto improperType =
                _forceField->findImproperTypeById(improper.getType());
            improper.setParams(improperType.getParams());
        };

        std::ranges::for_each(
            _forceField->get_improperDihedrals(),
            addForceFieldParameters
        );

        _nImproperTypes = _forceField->get_improperDihedralTypes().size();

        _forceField->clearImproperDihedralTypes();
    }

    /**
     * @brief write setup information to log output
     *
     */
    void ForceFieldSetup::writeSetupInfo()
    {
        const auto nBonds     = _forceField->get_bonds().size();
        const auto nAngles    = _forceField->get_angles().size();
        const auto nDihedrals = _forceField->get_dihedrals().size();
        const auto nImproperDihedrals =
            _forceField->get_improperDihedrals().size();

        const auto nBondMsg     = std::format("Bonds:     {}", nBonds);
        const auto nAngleMsg    = std::format("Angles:    {}", nAngles);
        const auto nDihedralMsg = std::format("Dihedrals: {}", nDihedrals);
        const auto nImproperMsg =
            std::format("Impropers: {}", nImproperDihedrals);

        const auto nBondTypeMsg =
            std::format("Bond Types:     {}", _nBondTypes);
        const auto nAngleTypeMsg =
            std::format("Angle Types:    {}", _nAngleTypes);
        const auto nDihedralTypeMsg =
            std::format("Dihedral Types: {}", _nDihedralTypes);
        const auto nImproperTypeMsg =
            std::format("Improper Types: {}", _nImproperTypes);

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(nBondMsg);
        logOutput.writeSetupInfo(nAngleMsg);
        logOutput.writeSetupInfo(nDihedralMsg);
        logOutput.writeSetupInfo(nImproperMsg);
        logOutput.writeEmptyLine();

        logOutput.writeSetupInfo(nBondTypeMsg);
        logOutput.writeSetupInfo(nAngleTypeMsg);
        logOutput.writeSetupInfo(nDihedralTypeMsg);
        logOutput.writeSetupInfo(nImproperTypeMsg);
        logOutput.writeEmptyLine();
    }

}   // namespace setup
