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

#include "cvs/bias/biasFactory.hpp"

#include <format>
#include <memory>
#include <mstd/types/ref.hpp>
#include <utility>
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvs/bias/harmonicBias.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/differenceCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "cvs/cvInfo/cvAliases.hpp"
#include "cvs/cvInfo/cvRestrictions.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "simulationBox.hpp"

namespace cv
{
    namespace
    {
        /**
         * @brief resolve global atom indices to atoms of the box
         *
         * @details SimulationBox keeps one flat atom list in global order
         * (the molecules hold consecutive slices of it), so this is a plain
         * indexed lookup. The range check mirrors the one in
         * SimulationBox::findMoleculeByGlobalAtomIndex but names the CV.
         */
        std::vector<molsys::Atom *> resolveAtoms(
            const CVSpec                       &spec,
            const std::vector<GlobalAtomIndex> &atomIndices,
            const molsys::SimulationBox        &simulationBox
        )
        {
            const auto &atoms = simulationBox.get_atoms();

            std::vector<molsys::Atom *> resolved;
            resolved.reserve(atomIndices.size());

            for (const auto index : atomIndices)
            {
                if (index.get() >= atoms.size())
                {
                    throw exc::UserInputException(
                        std::format(
                            "CV '{}': atom {} does not exist - the system has "
                            "{} atoms",
                            spec.label.get(),
                            index.get() + 1,
                            atoms.size()
                        )
                    );
                }

                resolved.emplace_back(atoms[index.get()].get());
            }

            return resolved;
        }

        /**
         * @brief get the atom indices of a spec of an atomic CV
         *
         * @details GyrationRadiusSettings is an AtomicCVSettings as well, but
         * a different alternative of the settings variant
         */
        const std::vector<GlobalAtomIndex> &_getAtomIndices(const CVSpec &spec)
        {
            if (const auto *atomic =
                    std::get_if<AtomicCVSettings>(&spec.settings))
            {
                return atomic->atomIndices;
            }

            if (const auto *gyration =
                    std::get_if<GyrationRadiusSettings>(&spec.settings))
            {
                return gyration->atomIndices;
            }

            throw exc::InternalException(
                std::format(
                    "CV '{}': the settings do not hold atom indices",
                    spec.label.get()
                )
            );
        }

        /**
         * @brief the CV file reader checks the number of atoms already, so a
         * wrong number is an internal error here
         */
        void _checkNumberOfAtoms(
            const CVSpec              &spec,
            std::size_t                nAtoms,
            const CVAtomsRestrictions &restrictions
        )
        {
            switch (restrictions.nAtomsCondition)
            {
                case Equality::EQ:
                    if (nAtoms != restrictions.nAtoms)
                    {
                        throw exc::InternalException(
                            std::format(
                                "CV '{}': expected {} atoms, got {}",
                                spec.label.get(),
                                restrictions.nAtoms,
                                nAtoms
                            )
                        );
                    }
                    break;
                case Equality::MIN:
                    if (nAtoms < restrictions.nAtoms)
                    {
                        throw exc::InternalException(
                            std::format(
                                "CV '{}': expected at least {} atoms, got {}",
                                spec.label.get(),
                                restrictions.nAtoms,
                                nAtoms
                            )
                        );
                    }
                    break;
            }
        }

        /**
         * @brief construct a CV of concrete type CV from resolved atoms
         *
         * @details CV::nAtoms is the number of constructor arguments, one
         * Atom* each
         */
        template <IsSimpleCV CV>
        std::unique_ptr<CV> makeAtomicCVOf(
            const CVSpec                &spec,
            const molsys::SimulationBox &simulationBox
        )
        {
            const auto &atomIndices = _getAtomIndices(spec);

            const auto restrictions = getCVAtomsRestrictions(spec.type);
            _checkNumberOfAtoms(spec, atomIndices.size(), restrictions);

            const auto atoms = resolveAtoms(spec, atomIndices, simulationBox);

            return std::make_unique<CV>(spec.label, spec.settings, atoms);
        }

        /**
         * @brief construct a CV of CV from resolved dependent CVs
         *
         * @details CV::nDependentCVs is the number of constructor arguments,
         * one dependent CV each
         */
        template <template <typename> class CVTemplate>   // e.g. DifferenceCV
        AnyCV makeCVOfCV(const CVSpec &spec, const CVRegistry &registry)
        {
            const auto cVofCVSettings = std::get<CVofCVSettings>(spec.settings);

            std::vector<const AnyCV *> resolvedCVs;
            resolvedCVs.reserve(cVofCVSettings.cvs.size());

            for (const auto &cvLabel : cVofCVSettings.cvs)
            {
                if (!registry.contains(cvLabel))
                {
                    throw exc::UserInputException(
                        std::format(
                            "CV '{}': dependent CV '{}' does not exist "
                            "in the "
                            "registry",
                            spec.label.get(),
                            cvLabel.get()
                        )
                    );
                }
                resolvedCVs.push_back(&registry.at(cvLabel));
            }

            return std::visit(
                [&]<typename Q>(const CVPtr<Q> &) -> AnyCV
                {
                    std::vector<mstd::Ref<CollectiveVariable<Q>>> dependents;
                    dependents.reserve(resolvedCVs.size());

                    for (const AnyCV *entry : resolvedCVs)
                    {
                        const auto *cvPtr = std::get_if<CVPtr<Q>>(entry);
                        if (cvPtr == nullptr)
                        {
                            throw exc::UserInputException(
                                std::format(
                                    "CV '{}': all dependent CVs must have the "
                                    "same value type",
                                    spec.label.get()
                                )
                            );
                        }
                        dependents.emplace_back(**cvPtr);
                    }

                    using Result = CVTemplate<Q>;   // DifferenceCV<Q>
                    return CVPtr<typename Result::value_type>(
                        std::make_unique<Result>(
                            dependents,
                            spec.label,
                            cVofCVSettings
                        )
                    );
                },
                *resolvedCVs.front()
            );
        }

        /**
         * @brief Check if a CV can be pending based on its type
         *
         * @param spec The specification of the collective variable
         * @return true if the CV can be pending, false otherwise
         */
        [[nodiscard]]
        bool canBePendingCV(const CVSpec &spec)
        {
            switch (spec.type)
            {
                case CVType::DifferenceCV: return true;
                case CVType::Distance:
                case CVType::Angle:
                case CVType::Dihedral:
                case CVType::GyrationRadius: return false;
            }

            std::unreachable();
        }

    }   // namespace

    /**
     * @brief Factory function to create a CV of the appropriate type based on
     * the CVSpec
     *
     * @param spec The specification of the collective variable
     * @param simulationBox The simulation box containing the atoms
     * @return An instance of AnyCV representing the created collective variable
     */
    std::optional<AnyCV> makeCV(
        const CVSpec                &spec,
        const molsys::SimulationBox &simulationBox,
        std::vector<CVSpec>         &pendingSpecs
    )
    {
        if (canBePendingCV(spec))
        {
            pendingSpecs.push_back(spec);
            return std::nullopt;
        }

        // the only switch on CVType; no default so that -Wswitch flags a
        // new enumerator
        switch (spec.type)
        {
            case CVType::Distance:
                return CVPtr<Distance>(
                    makeAtomicCVOf<DistanceCV>(spec, simulationBox)
                );
            case CVType::Angle:
                return CVPtr<Angle>(makeAtomicCVOf<AngleCV>(spec, simulationBox)
                );
            case CVType::Dihedral:
                return CVPtr<Angle>(
                    makeAtomicCVOf<DihedralCV>(spec, simulationBox)
                );
            case CVType::GyrationRadius:
                return CVPtr<Distance>(
                    makeAtomicCVOf<GyrationRadiusCV>(spec, simulationBox)
                );
            case CVType::DifferenceCV: break;
        }

        throw exc::InternalException(
            std::format("Unsupported CV type '{}'", spec.label.toString())
        );
    }

    /**
     * @brief Factory function to create a pending CV of the appropriate type
     * based on the CVSpec
     *
     * @param spec The specification of the collective variable
     * @param simulationBox The simulation box containing the atoms
     * @param pendingSpecs A vector to store pending CV specifications
     * @return An instance of AnyCV representing the created collective
     * variable, or std::nullopt if pending
     */
    AnyCV makePendingCV(const CVSpec &spec, CVRegistry &cvRegistry)
    {
        if (!canBePendingCV(spec))
        {
            throw exc::InternalException(
                std::format(
                    "CV of type '{}' cannot be pending",
                    spec.label.toString()
                )
            );
        }

        // the only switch on CVType; no default so that -Wswitch flags a
        // new enumerator
        switch (spec.type)
        {
            case CVType::DifferenceCV:
                return makeCVOfCV<DifferenceCV>(spec, cvRegistry);
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius: break;
        }

        throw exc::InternalException(
            std::format(
                "Failed to create pending CV for type '{}'",
                spec.label.toString()
            )
        );
    }

    /**
     * @brief Factory function to create multiple CVs based on their
     * specifications
     *
     * @param specs A span of CV specifications to be created
     * @param simulationBox The simulation box containing the atoms
     * @return A registry mapping CV labels to their corresponding AnyCV
     * instances
     */
    CVRegistry makeCVs(
        std::span<const CVSpec>      specs,
        const molsys::SimulationBox &simulationBox
    )
    {
        CVRegistry cvs;
        cvs.reserve(specs.size());

        std::vector<CVSpec> pendingSpecs;

        for (const auto &spec : specs)
        {
            auto cv = makeCV(spec, simulationBox, pendingSpecs);

            if (!cv.has_value())
                continue;

            const auto inserted =
                cvs.emplace(spec.label, std::move(cv.value()));

            if (!inserted.second)
            {
                throw exc::UserInputException(
                    std::format(
                        "CV label '{}' is defined more than once",
                        spec.label.get()
                    )
                );
            }
        }

        if (!pendingSpecs.empty())
            addPendingCVs(std::move(pendingSpecs), cvs);

        return cvs;
    }

    /**
     * @brief Add pending CVs to the registry
     *
     * @param pendingSpecs The list of CV specifications that are pending
     * creation
     * @param cvs The registry to which the pending CVs will be added
     */
    void addPendingCVs(std::vector<CVSpec> pendingSpecs, CVRegistry &cvs)
    {
        while (!pendingSpecs.empty())
        {
            const auto before = pendingSpecs.size();
            std::erase_if(
                pendingSpecs,
                [&](const CVSpec &spec)
                {
                    const auto &deps =
                        std::get<CVofCVSettings>(spec.settings).cvs;

                    if (!std::ranges::all_of(
                            deps,
                            [&](const CVLabel &dep)
                            { return cvs.contains(dep); }
                        ))
                    {
                        return false;
                    }

                    if (cvs.contains(spec.label))
                    {
                        throw exc::UserInputException(
                            std::format(
                                "CV label '{}' is defined more than once",
                                spec.label.get()
                            )
                        );
                    }

                    cvs.emplace(spec.label, makePendingCV(spec, cvs));
                    return true;
                }
            );
            if (pendingSpecs.size() == before)
            {
                throw exc::InternalException(
                    "CV dependencies cannot be resolved (cycle?)"
                );
            }
        }
    }

    /**
     * @brief Factory function to create a bias based on its specification
     *
     * @param spec The specification of the bias to be created
     * @param cvs The registry of collective variables available for the bias
     * @return A unique pointer to the created Bias instance
     */
    std::unique_ptr<Bias> makeBias(const BiasSpec &spec, const CVRegistry &cvs)
    {
        return std::visit(
            [&]<typename Q>(const HarmonicSpec<Q> &harmonicSpec)
                -> std::unique_ptr<Bias>
            {
                const auto it = cvs.find(harmonicSpec.cv);

                if (it == cvs.end())
                {
                    throw exc::UserInputException(
                        std::format(
                            "harmonic bias: unknown CV label '{}'",
                            harmonicSpec.cv.get()
                        )
                    );
                }

                const auto *cv = std::get_if<CVPtr<Q>>(&it->second);

                if (cv == nullptr)
                {
                    throw exc::InternalException(
                        std::format(
                            "harmonic bias on '{}': the CV has a different "
                            "value type than the bias",
                            harmonicSpec.cv.get()
                        )
                    );
                }

                return std::make_unique<HarmonicBias<Q>>(
                    **cv,
                    harmonicSpec.target,
                    harmonicSpec.k
                );
            },
            spec
        );
    }

}   // namespace cv
