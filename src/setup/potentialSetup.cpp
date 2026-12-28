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

#include "potentialSetup.hpp"

#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "coulombReactionField.hpp"
#include "coulombShiftedPotential.hpp"
#include "coulombWolf.hpp"
#include "exceptions.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "forceFieldSettings.hpp"
#include "guffNonCoulomb.hpp"
#include "logOutput.hpp"
#include "potential.hpp"
#include "potentialSettings.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"

namespace setup
{

    /**
     * @brief wrapper to create PotentialSetup object and call setup
     *
     * @param settings The simulation settings containing potential and force
     * field configurations.
     * @param engine The engine instance where the potential will be set up.
     * @param simulationBox The simulation box defining the system's spatial
     * boundaries.
     */
    void setupPotential(
        const Settings        &settings,
        pot::Potential        &potential,
        molsys::SimulationBox &simulationBox
    )
    {
        out::LogOutput::get().writeSetup("MM potential", true);

        PotentialSetup potentialSetup(settings, simulationBox);
        potentialSetup.setup(potential);
    }

    /**
     * @brief Construct a new Potential Setup:: Potential Setup object
     *
     * @param settings The simulation settings containing potential and force
     * field configurations.
     * @param simulationBox The simulation box defining the system's spatial
     * boundaries.
     */
    PotentialSetup::PotentialSetup(
        const Settings        &settings,
        molsys::SimulationBox &simulationBox
    )
        : _settings(settings), _simulationBox(simulationBox)
    {
    }

    /**
     * @brief sets all nonBonded potential types
     *
     * @details if forceFieldNonCoulombics are activated it sets up also the
     * nonCoulombic pairs
     *
     * @note setupNonCoulomb() is idempotent: it only (re-)creates the
     * non-Coulomb potential if it does not already have the concrete type
     * required by the current settings. This matters because
     * setupRequestedJob() reads the parameter file into a non-Coulomb
     * potential made by makeNonCoulombPotential() and installs it in the
     * engine, and calling setupNonCoulomb() again here must not discard the
     * nonCoulombic pairs already read from the parameter file.
     *
     */
    void PotentialSetup::setup(pot::Potential &potential)
    {
        setupCoulomb(potential);
        setupNonCoulomb(potential);

        if (_settings->forceFieldSettings.isNonCoulombicActive())
            setupNonCoulombicPairs(potential);

        writeSetupInfo();
    }

    /**
     * @brief creates a non-Coulomb potential based on the current force field
     * settings
     *
     * @param settings
     * @return std::unique_ptr<pot::NonCoulombPotential>
     */
    std::unique_ptr<pot::NonCoulombPotential> PotentialSetup::
        makeNonCoulombPotential(const ForceFieldSettings &settings)
    {
        if (settings.isNonCoulombicActive())
            return std::make_unique<pot::ForceFieldNonCoulomb>();

        return std::make_unique<pot::GuffNonCoulomb>();
    }

    /**
     * @brief sets coulomb potential type
     *
     * @details possible types are:
     * 1) none (shifted coulomb potential)
     * 2) reaction field long range correction
     * 2) wolf long range correction
     *
     */
    void PotentialSetup::setupCoulomb(pot::Potential &potential)
    {
        const auto &potentialSettings = _settings->potentialSettings;
        const auto  wolfParam         = potentialSettings.get_wolfParameter();
        const auto  rfEpsilon = potentialSettings.get_reactionFieldEpsilon();

        switch (potentialSettings.get_coulombLRType())
        {
            using enum CoulombLongRangeType;

            case REACTION_FIELD:
                potential.setCoulombPotential(
                    std::make_unique<pot::CoulombReactionField>(
                        potentialSettings,
                        rfEpsilon
                    )
                );
                return;

            case WOLF:
                potential.setCoulombPotential(
                    std::make_unique<pot::CoulombWolf>(
                        potentialSettings,
                        wolfParam
                    )
                );
                return;

            case SHIFTED: break;
        }

        potential.setCoulombPotential(
            std::make_unique<pot::CoulombShiftedPotential>(potentialSettings)
        );
    }

    /**
     * @brief sets nonCoulomb potential type
     *
     * @details decides wether to use Guff or ForceFieldNonCoulomb potential.
     * If the non-Coulomb potential already has the required concrete type
     * (e.g. because setupNonCoulombPotentialType() already created it
     * before the parameter file was read) this is a no-op, so that any
     * nonCoulombic pairs already added to it are not discarded.
     *
     */
    void PotentialSetup::setupNonCoulomb(pot::Potential &potential)
    {
        const auto &existingPot = potential.get_nonCoulombPot();

        if (!_settings->forceFieldSettings.isNonCoulombicActive())
        {
            if (dynamic_cast<pot::GuffNonCoulomb *>(existingPot.get()) ==
                nullptr)
                potential.setNonCoulombPotential(
                    std::make_unique<pot::GuffNonCoulomb>()
                );
        }
        else
        {
            if (dynamic_cast<pot::ForceFieldNonCoulomb *>(existingPot.get()) ==
                nullptr)
                potential.setNonCoulombPotential(
                    std::make_unique<pot::ForceFieldNonCoulomb>()
                );
        }
    }

    /**
     * @brief sets up nonCoulombic pairs in the ForceFieldNonCoulomb potential
     *
     * @details Following steps are performed:
     * 1) calculate energy and force cut off for each nonCoulombic pair
     * 2) determine internal global vdw types
     * 3) check if all self interacting non coulombics are set
     * 4) sort self interacting non coulombics
     * 5) check if all self interacting non coulombics are set
     * 6) fill diagonal elements of nonCoulombicPairsMatrix
     * 7) fill non diagonal elements of nonCoulombicPairsMatrix
     *
     * @throws ParameterFileException if not all self interacting
     * non coulombics are set
     *
     */
    void PotentialSetup::setupNonCoulombicPairs(pot::Potential &potential)
    {
        auto &nonCoulPot = dynamic_cast<pot::ForceFieldNonCoulomb &>(
            *potential.get_nonCoulombPot()
        );
        nonCoulPot.setupNonCoulombicCutoffs();

        const auto &extToIntVDWTypes =
            _simulationBox->get_externalToInternalGlobalVDWTypes();

        _simulationBox->setupExternalToInternalGlobalVdwTypesMap();
        nonCoulPot.determineInternalGlobalVdwTypes(extToIntVDWTypes);

        const auto nGlobalVdwTypes =
            _simulationBox->get_externalGlobalVdwTypes().size();
        auto selfNonCoulPairs = nonCoulPot.getSelfInteractionNonCoulPairs();

        if (selfNonCoulPairs.size() != nGlobalVdwTypes)
        {
            throw exc::ParameterFileException(
                "Not all self interacting non coulombics were set in the "
                "noncoulombics section of the parameter file"
            );
        }

        std::ranges::sort(
            selfNonCoulPairs,
            [](const auto &nonCoulombicPair1, const auto &nonCoulombicPair2)
            {
                const auto &internalType1 =
                    nonCoulombicPair1->getInternalType1();
                const auto &internalType2 =
                    nonCoulombicPair2->getInternalType1();
                return internalType1 < internalType2;
            }
        );

        nonCoulPot.fillDiagOfNonCoulPairsMatrix(selfNonCoulPairs);
        nonCoulPot.fillOffDiagOfNonCoulPairsMatrix();
    }

    /**
     * @brief writes setup information to log file
     *
     */
    void PotentialSetup::writeSetupInfo() const
    {
        writeCoulombInfo();
        writeNonCoulombInfo();
    }

    /**
     * @brief writes coulomb potential setup information to log file
     *
     */
    void PotentialSetup::writeCoulombInfo() const
    {
        auto       &log               = out::LogOutput::get();
        const auto &potentialSettings = _settings->potentialSettings;

        const auto coulLRType = potentialSettings.get_coulombLRType();

        log.writeSetupInfo(
            std::format(
                "Coulomb long range type: {}",
                CoulombLongRangeTypeMeta::toString(coulLRType)
            )
        );
        log.writeEmptyLine();

        const auto  coulRCut  = potentialSettings.get_coulombRadiusCutoff();
        InvDistance wolfParam = InvDistance::zero();
        auto        rfEpsilon = 0.0;

        if (coulLRType == CoulombLongRangeType::WOLF)
            wolfParam = potentialSettings.get_wolfParameter();

        if (coulLRType == CoulombLongRangeType::REACTION_FIELD)
            rfEpsilon = potentialSettings.get_reactionFieldEpsilon();

        const auto coulRCutStr =
            std::format("Coulomb radius cut-off: {}", coulRCut);
        log.writeSetupInfo(coulRCutStr);

        if (coulLRType == CoulombLongRangeType::WOLF)
        {
            const auto wolfParamStr =
                std::format("Wolf parameter:         {}", wolfParam);
            log.writeSetupInfo(wolfParamStr);
        }
        else if (coulLRType == CoulombLongRangeType::REACTION_FIELD)
        {
            const auto rfEpsilonStr = std::format(
                "Reaction-field static relative permittivity: {}",
                rfEpsilon
            );
            log.writeSetupInfo(rfEpsilonStr);
        }

        log.writeEmptyLine();
    }

    /**
     * @brief writes non-coulomb potential setup information to log file
     *
     */
    void PotentialSetup::writeNonCoulombInfo() const
    {
        auto &log = out::LogOutput::get();

        if (_settings->forceFieldSettings.isNonCoulombicActive())
        {
            const auto nGlobalVdwTypes =
                _simulationBox->get_externalGlobalVdwTypes().size();

            log.writeSetupInfo(
                std::format("Non-coulombic potential: ForceField")
            );
            log.writeSetupInfo(
                std::format("Total Global VDW types:  {}", nGlobalVdwTypes)
            );
        }
        else
        {
            log.writeSetupInfo("Non-coulombic potential: Guff");
        }

        log.writeEmptyLine();
    }

}   // namespace setup
