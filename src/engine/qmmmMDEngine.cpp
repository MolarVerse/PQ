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

#include "qmmmMDEngine.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <vector>

#include "box.hpp"
#include "celllist.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "generalSettings.hpp"
#include "hybridConfigurator.hpp"
#include "hybridSettings.hpp"
#include "integrator.hpp"
#include "interWater.hpp"
#include "intraNonBonded.hpp"
#include "intraNonBondedMap.hpp"
#include "intraWater.hpp"
#include "manostat.hpp"
#include "mdEngine.hpp"
#include "molecule.hpp"
#include "physicalData.hpp"
#include "qmRunner.hpp"
#include "randomNumberGenerator.hpp"
#include "resetKinetics.hpp"
#include "settings.hpp"
#include "thermostat.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "virial.hpp"

namespace engine
{
    namespace
    {
        /**
         * @brief Generate distance-based, unnormalized molecule weights.
         *
         * @param smoothingMol The smoothing molecule whose force deficit is
         * being redistributed.
         * @param recipientMolecules Recipient CORE/LAYER molecules.
         *
         * @return A vector with one switched-polynomial weight per recipient
         * molecule.
         *
         * @details Weights are computed from center-of-mass distance using
         * weightingRadius = 2 * the layer radius. For x = d/R
         * and x < 1, the switch is S(x)=1-10x^3+15x^4-6x^5; otherwise the
         * weight is 0. The returned values are unnormalized and normalized by
         * the caller.
         */
        std::vector<double> getDistanceWeights(
            const molsys::Molecule &smoothingMol,
            const std::vector<std::reference_wrapper<molsys::Molecule>>
                           &recipientMolecules,
            const Distance &layerRadius
        )
        {
            const auto          weightingRadius = 2.0 * layerRadius;
            std::vector<double> weights;
            weights.reserve(recipientMolecules.size());

            const auto      &smoothingCOM = smoothingMol.getCenterOfMass();
            constexpr double x3Coeff      = 10.0;
            constexpr double x4Coeff      = 15.0;
            constexpr double x5Coeff      = 6.0;

            for (const auto &recipientMol : recipientMolecules)
            {
                const auto delta =
                    recipientMol.get().getCenterOfMass() - smoothingCOM;

                const auto distance = linalg::norm(delta);

                Quantity switchedWeight = 0.0;
                if (weightingRadius > 0.0)
                {
                    const auto x = distance / weightingRadius;

                    if (x < 1.0)
                    {
                        const auto x_3 = x * x * x;
                        const auto x_4 = x_3 * x;
                        const auto x_5 = x_4 * x;

                        switchedWeight =
                            1 - x3Coeff * x_3 + x4Coeff * x_4 - x5Coeff * x_5;
                    }
                }

                weights.push_back(switchedWeight.numerical_value_in(one));
            }

            return weights;
        }
    }   // namespace

    /**
     * @brief Construct a new QMMMMDEngine object
     *
     * @param settings The simulation settings used to configure the engine
     *
     * @details This constructor initializes the QMMMMDEngine with the
     * provided settings and sets up the random number generator based on
     * the general settings.
     */
    QMMMMDEngine::QMMMMDEngine(
        const Settings      &settings,
        EngineData          &engineData,
        MDEngineData        &mdEngineData,
        QMCapableEngineData &qmCapableEngineData
    )
        : HybridMDEngine(
              settings,
              engineData,
              mdEngineData,
              qmCapableEngineData
          ),
          _rng(rng::RandomNumberGenerator::create(settings.generalSettings)),
          _qmmmPhysicalData(std::make_unique<physicalData::PhysicalData>())
    {
    }

    QMMMMDEngine::~QMMMMDEngine() = default;

    /**
     * @brief calculate QM/MM forces
     *
     */
    void QMMMMDEngine::calculateForces()
    {
        _get_hybridConfigurator()->calculateInnerRegionCenter(
            *_get_simulationBox()
        );
        _get_hybridConfigurator()->shiftAtomsToInnerRegionCenter(
            *_get_simulationBox()
        );
        _get_hybridConfigurator()->assignHybridZones(*_get_simulationBox());
        _moltypeCheck();
        _get_hybridConfigurator()->calculateSmoothingFactors(
            *_get_simulationBox()
        );
        _get_cellList()->updateCellList(
            *_get_simulationBox(),
            _get_settings()->potentialSettings.get_coulombRadiusCutoff(),
            _get_settings()->generalSettings
        );
        _get_physicalData()->set_numberOfSmoothingMol(
            static_cast<double>(std::ranges::distance(
                _get_simulationBox()->getMoleculesInsideZone(
                    molsys::HybridZone::SMOOTHING
                )
            ))
        );

        _applySmoothing();

        _combineInnerOuterForces();
        _get_hybridConfigurator()->shiftAtomsBackToInitialPositions(
            *_get_simulationBox()
        );
    }

    /**
     * @brief Apply the selected smoothing method for QM/MM boundary
     * treatment
     *
     * @throws HybridMDEngineException if an unknown smoothing method is
     * requested
     *
     * @details This function dispatches to the appropriate smoothing
     * algorithm (hotspot or exact) based on the user-configured smoothing
     * method setting. The smoothing method determines how forces and
     * energies are calculated in the boundary region between QM and MM
     * zones. This is a wrapper function that delegates to either
     * applyHotspotSmoothing() or applyExactSmoothing().
     */
    void QMMMMDEngine::_applySmoothing()
    {
        using enum SmoothingMethod;

        const auto &smoothingMethod =
            _get_settings()->hybridSettings.get_smoothing();

        switch (smoothingMethod)
        {
            case HOTSPOT: _applyHotspotSmoothing(); break;
            case EXACT: _applyExactSmoothing(); break;
        }
    }

    /**
     * @brief Apply exact smoothing algorithm for QM/MM boundary treatment
     *
     * @details This function implements the exact smoothing algorithm by
     * iterating through all 2^n combinations of smoothing molecules being
     * active/inactive in the inner (QM) region.
     *
     * @note Computational cost: O(2^n) where n = number of smoothing
     * molecules
     */
    void QMMMMDEngine::_applyExactSmoothing()
    {
        using enum molsys::Periodicity;
        using std::ranges::distance;

        VirialPerMol virial     = VirialPerMol::zero();
        auto         numQMAtoms = 0.0;
        auto        &simBox     = *_get_simulationBox();
        auto        &atoms      = simBox.getAtoms();
        const auto   nSmMol     = static_cast<size_t>(distance(
            simBox.getMoleculesInsideZone(molsys::HybridZone::SMOOTHING)
        ));

        const auto nConfigurations = _numberOfSmoothingConfigurations(nSmMol);

        auto &physData = *_get_physicalData();

        // Loop over all combinations of smoothing molecules
        for (size_t i = 0; i < nConfigurations; ++i)
        {
            // STEP 1: Generate set of inactive molecules and calculate
            // associated global smoothing factor for this configuration
            const auto inactiveSmMol =
                _generateInactiveSmoothingMoleculeSet(i, nSmMol);
            const auto globalSmF =
                _calculateGlobalSmoothingFactor(inactiveSmMol);

            // STEP 2: Setup and run QM calculation, accumulate QM forces
            // and QM virial contribution and the number of QM atoms for
            // this combination
            configurator::HybridConfigurator::activateMolecules(simBox);
            configurator::HybridConfigurator::deactivateOuterMolecules(simBox);
            configurator::HybridConfigurator::deactivateSmoothingMolecules(
                inactiveSmMol,
                simBox
            );

            numQMAtoms += static_cast<double>(simBox.getNumberOfActiveAtoms()) *
                          globalSmF;

            // to not carry over qm_charges of atoms which are not qm
            // anymore
            simBox.resetQMCharges();

            _get_qmRunner()->run(
                simBox,
                physData,
                NON_PERIODIC,
                _get_settings()->fileSettings,
                _get_settings()->hybridSettings
            );
            _calculateQMReferenceEnergy();

            virial += virial::calculateQMVirial(simBox) * globalSmF;
            virial += virial::intraMolecularVirialCorrection(
                          simBox,
                          _get_settings()->manostatSettings
                      ) *
                      globalSmF;
            _addScaledCurrentForcesToInnerAndReset(atoms, globalSmF);

            // STEP 3: Setup and run MM calculation, accumulate MM forces
            // and MM virial contribution
            configurator::HybridConfigurator::toggleMoleculeActivation(simBox);

            if (_get_settings()->generalSettings.isCellListActivated())
            {
                _get_cellList()->assignMoleculeHybridZoneIndices();
                _get_cellList()->assignWaterMoleculeIndices(
                    simBox,
                    _get_settings()->waterModelSettings
                );
            }

            _calculateQMMMForces();

            _get_intraNonBonded()->calculate(
                simBox,
                physData,
                _get_settings()->potentialSettings,
                *_get_potential()->get_nonCoulombPot(),
                *_get_potential()->get_coulombPotential()
            );

            virial += virial::calculateVirial(simBox) * globalSmF;
            virial += virial::intraMolecularVirialCorrection(
                          simBox,
                          _get_settings()->manostatSettings
                      ) *
                      globalSmF;
            _addScaledCurrentForcesToOuterAndReset(atoms, globalSmF);

            // bonded interactions directly add to physical data virial
            physData.set_virial(VirialPerMol::zero());

            _get_forceField()->calculateBondedInteractions(
                simBox,
                physData,
                _get_settings()->potentialSettings,
                *_get_potential()->get_nonCoulombPot(),
                *_get_potential()->get_coulombPotential()
            );

            _get_intraWater()->calculate(simBox, physData);

            virial += physData.get_virial() * globalSmF;
            virial += virial::intraMolecularVirialCorrection(
                          simBox,
                          _get_settings()->manostatSettings
                      ) *
                      globalSmF;
            _addScaledCurrentForcesToOuterAndReset(atoms, globalSmF);

            // STEP 4: Scale and accumulate hybrid energies and delete temp
            // files --> following configs cannot continue if the QM calc
            // fails
            _scaleAndAccumulateEnergies(globalSmF);
            physData.resetEnergies();
            deleteTmpFiles();
        }

        // STEP 5: Set energies, virial and numQMAtoms to accumulated values
        _moveEnergiesToPhysicalData();
        physData.set_virial(virial);
        physData.set_nQMAtoms(numQMAtoms);
    }

    /**
     * @brief Apply hotspot smoothing algorithm for QM/MM boundary treatment
     *
     * @details This function implements the hotspot smoothing algorithm by
     * running separate QM and MM calculations and scaling forces of
     * smoothing molecules according to their individual smoothing factors.
     * More computationally efficient than exact smoothing but less
     * rigorous.
     *
     * @warning The energies yielded by this smoothing method are not
     * correct
     *
     * @note Computational cost: O(1) - constant time regardless of number
     * of smoothing molecules
     */
    void QMMMMDEngine::_applyHotspotSmoothing()
    {
        using enum molsys::Periodicity;

        auto        &atoms  = _get_simulationBox()->getAtoms();
        VirialPerMol virial = VirialPerMol::zero();

        // Set number of QM atoms in physical data for output purposes
        _setNumberOfQMAtoms();

        auto &simBox   = *_get_simulationBox();
        auto &physData = *_get_physicalData();

        // STEP 1: Setup and run QM calculation, scale forces of smoothing
        // molecules with smF
        configurator::HybridConfigurator::activateMolecules(simBox);
        configurator::HybridConfigurator::deactivateOuterMolecules(simBox);

        _get_qmRunner()->run(
            simBox,
            physData,
            NON_PERIODIC,
            _get_settings()->fileSettings,
            _get_settings()->hybridSettings
        );
        _calculateQMReferenceEnergy();

        _scaleSmoothingMoleculeForcesInner();
        virial += virial::calculateQMVirial(*_get_simulationBox());
        virial += virial::intraMolecularVirialCorrection(
            simBox,
            _get_settings()->manostatSettings
        );
        _addCurrentForcesToInnerAndReset(atoms);

        // STEP 2: Setup and run inter-nonbonded calculation between
        // MM-MM , CORE-MM , LAYER+SMOOTHING-MM and scale forces of
        // smoothing molecules with smF
        configurator::HybridConfigurator::toggleMoleculeActivation(simBox);

        if (_get_settings()->generalSettings.isCellListActivated())
        {
            _get_cellList()->assignMoleculeHybridZoneIndices();
            _get_cellList()->assignWaterMoleculeIndices(
                *_get_simulationBox(),
                _get_settings()->waterModelSettings
            );
        }

        _calculateQMMMForces();

        _scaleSmoothingMoleculeForcesInner();
        virial += virial::calculateVirial(*_get_simulationBox());
        virial += virial::intraMolecularVirialCorrection(
            *_get_simulationBox(),
            _get_settings()->manostatSettings
        );
        _addCurrentForcesToOuterAndReset(atoms);

        // STEP 3: Calculate inter-nonbonded forces between SMOOTHING
        // molecules and scale forces of smoothing molecules with (1 - smF)

        _get_potential()->calculateHotspotSmoothingMMForces(
            simBox,
            physData,
            *_get_cellList(),
            _get_settings()->waterModelSettings,
            _get_settings()->potentialSettings
        );

        _get_interWater()->calculateHotspotSmoothingMMForces(
            simBox,
            physData,
            *_get_potential()->get_coulombPotential(),
            *_get_cellList(),
            _get_settings()->potentialSettings
        );

        _scaleSmoothingMoleculeForcesOuter();
        virial += virial::calculateVirial(*_get_simulationBox());
        virial += virial::intraMolecularVirialCorrection(
            simBox,
            _get_settings()->manostatSettings
        );
        _addCurrentForcesToOuterAndReset(atoms);

        // STEP 4: Setup and run intra-nonbonded calculation and scale
        // forces of smoothing molecules with (1 - smF)

        configurator::HybridConfigurator::activateSmoothingMolecules(simBox);

        _get_intraNonBonded()->calculate(
            simBox,
            physData,
            _get_settings()->potentialSettings,
            *_get_potential()->get_nonCoulombPot(),
            *_get_potential()->get_coulombPotential()
        );

        _scaleSmoothingMoleculeForcesOuter();
        virial += virial::calculateVirial(simBox);
        virial += virial::intraMolecularVirialCorrection(
            simBox,
            _get_settings()->manostatSettings
        );
        _addCurrentForcesToOuterAndReset(atoms);

        // STEP 5: Run intra-bonded calculation and scale forces of
        // smoothing molecules with (1 - smF)

        // bonded interactions directly add to physical data virial
        _get_physicalData()->set_virial(VirialPerMol::zero());

        _get_forceField()->calculateBondedInteractions(
            simBox,
            physData,
            _get_settings()->potentialSettings,
            *_get_potential()->get_nonCoulombPot(),
            *_get_potential()->get_coulombPotential()
        );

        _get_intraWater()->calculate(simBox, physData);

        _scaleSmoothingMoleculeForcesOuter();
        virial += _get_physicalData()->get_virial();
        virial += virial::intraMolecularVirialCorrection(
            simBox,
            _get_settings()->manostatSettings
        );
        _addCurrentForcesToOuterAndReset(atoms);

        _get_physicalData()->set_virial(virial);
    }

    /**
     * @brief Set the number of QM atoms in physical data for output
     * purposes
     *
     * @details This function temporarily configures the simulation box to
     * count only QM atoms by activating all molecules and then deactivating
     * outer molecules. The count is stored in physical data and then all
     * molecules are reactivated to restore the original state.
     */
    void QMMMMDEngine::_setNumberOfQMAtoms()
    {
        auto &simBox = *_get_simulationBox();
        configurator::HybridConfigurator::activateMolecules(simBox);
        configurator::HybridConfigurator::deactivateOuterMolecules(simBox);
        const auto nQMAtoms = simBox.getNumberOfActiveAtoms();
        _get_physicalData()->set_nQMAtoms(static_cast<double>(nQMAtoms));
        configurator::HybridConfigurator::activateMolecules(simBox);
    }

    /**
     * @brief Store the summed QM reference energies of all QM molecules in
     * PhysicalData; they are subtracted from the total energy
     *
     * @details Must be called directly after the QM calculation, while
     * exactly the QM molecules are active. Without it, E_tot jumps by a
     * molecule's QM energy whenever it enters or leaves the QM region.
     * Molecules without a moltype entry have no reference energy.
     */
    void QMMMMDEngine::_calculateQMReferenceEnergy()
    {
        auto        &simBox          = *_get_simulationBox();
        auto        &moleculeTypes   = simBox.get_moleculeTypes();
        EnergyPerMol referenceEnergy = EnergyPerMol::zero();

        for (const auto &mol : simBox.getMolecules())
        {
            if (!mol.isActive())
            {
                continue;
            }

            const auto isMoltype = [&mol](const auto &moleculeType)
            { return moleculeType.getMoltype() == mol.getMoltype(); };

            const auto moleculeType =
                std::ranges::find_if(moleculeTypes, isMoltype);

            if (moleculeType != moleculeTypes.end())
            {
                referenceEnergy += moleculeType->getQMReferenceEnergy();
            }
        }

        _get_physicalData()->set_qmReferenceEnergy(referenceEnergy);
    }

    /**
     * @brief Validates that all non-core molecules have a non-zero moltype
     *
     * @details This function iterates through all molecules and verifies
     * that each molecule outside the QM core has a moltype that is not
     * zero.
     *
     * @throws HybridMDEngineException if any non-core molecule has moltype
     * == 0
     */
    void QMMMMDEngine::_moltypeCheck()
    {
        size_t count = 0;
        for (const auto &mol : _get_simulationBox()->getMolecules())
        {
            if (mol.getMoltype() == MolType{0} &&
                mol.getHybridZone() != molsys::HybridZone::CORE)
            {
                throw exc::HybridMDEngineException(
                    std::format(
                        "Molecule number {} is outside the QM core and has "
                        "moltype 0. All molecules outside the QM core must "
                        "have a non-zero moltype assigned.",
                        count
                    )
                );
            }
            ++count;
        }
    }

    /**
     * @brief Scale current PhysicalData energies and add them to the
     * internal QM/MM PhysicalData object. Used for the exact smoothing
     * method.
     *
     * @param globalSmF Global smoothing factor for the current
     * configuration.
     */
    void QMMMMDEngine::_scaleAndAccumulateEnergies(double globalSmF)
    {
        auto &physData = *_get_physicalData();
        _qmmmPhysicalData->addQMEnergy(physData.get_qmEnergy() * globalSmF);
        _qmmmPhysicalData->addQMReferenceEnergy(
            physData.get_qmReferenceEnergy() * globalSmF
        );
        _qmmmPhysicalData->addCoulombEnergy(
            physData.get_coulombEnergy() * globalSmF
        );
        _qmmmPhysicalData->addNonCoulombEnergy(
            physData.get_nonCoulombEnergy() * globalSmF
        );
        _qmmmPhysicalData->addBondEnergy(physData.get_bondEnergy() * globalSmF);
        _qmmmPhysicalData->addAngleEnergy(
            physData.get_angleEnergy() * globalSmF
        );
        _qmmmPhysicalData->addDihedralEnergy(
            physData.get_dihedralEnergy() * globalSmF
        );
        _qmmmPhysicalData->addImproperEnergy(
            physData.get_improperEnergy() * globalSmF
        );
        _qmmmPhysicalData->set_intraCoulombEnergy(
            _qmmmPhysicalData->get_intraCoulombEnergy() +
            (physData.get_intraCoulombEnergy() * globalSmF)
        );
        _qmmmPhysicalData->set_intraNonCoulombEnergy(
            _qmmmPhysicalData->get_intraNonCoulombEnergy() +
            (physData.get_intraNonCoulombEnergy() * globalSmF)
        );
    }

    /**
     * @brief Transfer internal accumulated energies from the QM/MM
     * PhysicalData object to PhysicalData and reset the internal object.
     * Used for the exact smoothing method.
     */
    void QMMMMDEngine::_moveEnergiesToPhysicalData()
    {
        auto &physData = *_get_physicalData();
        physData.set_qmEnergy(_qmmmPhysicalData->get_qmEnergy());
        physData.set_qmReferenceEnergy(_qmmmPhysicalData->get_qmReferenceEnergy(
        ));
        physData.set_coulombEnergy(_qmmmPhysicalData->get_coulombEnergy());
        physData.set_nonCoulombEnergy(_qmmmPhysicalData->get_nonCoulombEnergy()
        );
        physData.set_bondEnergy(_qmmmPhysicalData->get_bondEnergy());
        physData.set_angleEnergy(_qmmmPhysicalData->get_angleEnergy());
        physData.set_dihedralEnergy(_qmmmPhysicalData->get_dihedralEnergy());
        physData.set_improperEnergy(_qmmmPhysicalData->get_improperEnergy());
        physData.set_intraCoulombEnergy(
            _qmmmPhysicalData->get_intraCoulombEnergy()
        );
        physData.set_intraNonCoulombEnergy(
            _qmmmPhysicalData->get_intraNonCoulombEnergy()
        );

        _qmmmPhysicalData.reset();
    }

    /**
     * @brief Dispatch QM-force redistribution for smoothing-zone molecules.
     * Not used in the code yet, as this requires a new smoothing method, see
     * issue #1012 https://github.com/MolarVerse/PQ/issues/1012
     *
     * @details Selects the redistribution strategy configured via
     * hybridSettings.getQMForceDist().
     * - EQUAL: redistribute each smoothing-molecule deficit equally to
     *   CORE/LAYER molecules, then split by atomic mass within each
     * molecule.
     * - RANDOM: redistribute each smoothing-molecule deficit randomly to
     *   CORE/LAYER molecules, then split by atomic mass within each
     * molecule.
     * - DISTANCE_WEIGHTED: redistribute each smoothing-molecule deficit
     * using switched-polynomial COM distance weights, then split by atomic
     * mass within each recipient molecule.
     *
     * @note For each smoothing molecule, the current atom forces are first
     * scaled by smF and only the force deficit F*(1-smF) is redistributed.
     *
     * @throws HybridMDEngineException if no CORE/LAYER recipient molecules
     * are available for redistribution.
     */
    void QMMMMDEngine::_distributeSmoothingMolQMForces()
    {
        const auto type = _get_settings()->hybridSettings.get_qmForceDist();
        std::vector<std::reference_wrapper<molsys::Molecule>>
            recipientMolecules;

        auto &simBox = *_get_simulationBox();

        for (auto &mol :
             simBox.getMoleculesInsideZone(molsys::HybridZone::CORE))
            recipientMolecules.emplace_back(mol);

        for (auto &mol :
             simBox.getMoleculesInsideZone(molsys::HybridZone::LAYER))
            recipientMolecules.emplace_back(mol);

        if (recipientMolecules.empty())
        {
            throw exc::HybridMDEngineException(
                "Cannot redistribute smoothing inner force: no CORE/LAYER "
                "molecules available."
            );
        }

        for (auto &smoothingMol :
             simBox.getMoleculesInsideZone(molsys::HybridZone::SMOOTHING))
        {
            const auto smF =
                smoothingMol.getSmoothingFactor().numerical_value_in(one);

            auto deficitForce = Force3D::zero();
            for (auto &atom : smoothingMol.getAtoms())
            {
                deficitForce += atom->getForce() * (1 - smF);
                atom->scaleForce(smF);
            }

            auto weights = std::vector<double>(recipientMolecules.size(), 0.0);

            switch (type)
            {
                using enum QMForceDist;

                case EQUAL:
                    weights = std::vector<double>(recipientMolecules.size(), 1);
                    break;
                case RANDOM:
                    weights = _getRandomWeights(recipientMolecules);
                    break;
                case DISTANCE_WEIGHTED:
                    weights = getDistanceWeights(
                        smoothingMol,
                        recipientMolecules,
                        _get_settings()->hybridSettings.get_layerRadius()
                    );
                    break;
            }

            // normalize weights to sum to 1
            auto weightSum = 0.0;
            for (const auto weight : weights) weightSum += weight;

            if (std::abs(weightSum) <= std::numeric_limits<double>::epsilon())
            {
                // fallback: equal distribution
                const auto equal = 1.0 / static_cast<double>(weights.size());
                for (auto &weight : weights) weight = equal;
            }
            else
            {
                for (auto &weight : weights) weight /= weightSum;
            }

            for (size_t i = 0; i < recipientMolecules.size(); ++i)
            {
                const auto molShare     = deficitForce * weights[i];
                auto      &recipientMol = recipientMolecules[i].get();
                const auto molMass      = recipientMol.getMolMass();

                for (auto &atom : recipientMol.getAtoms())
                {
                    const auto massFraction = atom->getMass() / molMass;
                    atom->addForce(
                        molShare * massFraction.numerical_value_in(one)
                    );
                }
            }
        }
    }

    /**
     * @brief Generate random, unnormalized molecule weights.
     *
     * @param recipientMolecules Recipient CORE/LAYER molecules.
     *
     * @return A vector with one random value in [0, 1] per recipient
     * molecule.
     *
     * @details The returned values are intentionally unnormalized. The
     * caller performs normalization and handles zero-sum fallback logic.
     */
    std::vector<double> QMMMMDEngine::_getRandomWeights(
        const std::vector<std::reference_wrapper<molsys::Molecule>>
            &recipientMolecules
    )
    {
        std::vector<double> randomWeights(recipientMolecules.size(), 0.0);

        for (auto &weight : randomWeights)
            weight = _rng.getUniformRealDistribution(0.0, 1);

        return randomWeights;
    }

    /**
     * @brief Calculate QM/MM forces for the current simulation step.
     *
     * @details This function delegates the calculation of QM/MM forces to the
     * appropriate potential objects, including the inter-water interactions.
     */
    void QMMMMDEngine::_calculateQMMMForces()
    {
        auto       &simBox   = *_get_simulationBox();
        auto       &physData = *_get_physicalData();
        const auto &settings = _get_settings();
        const auto &cellList = *_get_cellList();

        _get_potential()->calculateQMMMForces(
            simBox,
            physData,
            cellList,
            settings->waterModelSettings,
            settings->potentialSettings
        );

        _get_interWater()->calculateQMMMForces(
            simBox,
            physData,
            *_get_potential()->get_coulombPotential(),
            cellList,
            settings->potentialSettings
        );
    }

}   // namespace engine
