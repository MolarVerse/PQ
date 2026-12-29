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

#include <algorithm>
#include <format>
#include <memory>
#include <mstd/types/ref.hpp>
#include <string>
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
#include "cvs/cv/vectorAngleCV.hpp"
#include "cvs/cvInfo/cvAliases.hpp"
#include "cvs/cvInfo/cvRestrictions.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "simulationBox.hpp"

namespace cv
{

    /**
     * @brief Factory function to create a CV of the appropriate type based on
     * the CVSpec
     *
     * @param spec The specification of the collective variable
     * @param simulationBox The simulation box containing the atoms
     * @param pendingSpecs The list to which the specification is added if the
     * CV is made of other CVs and has to be created later
     * @return An instance of AnyCV representing the created collective
     * variable, or std::nullopt if the CV is pending
     */
    std::optional<AnyCV> BiasFactory::_makeCV(
        const CVSpec          &spec,
        molsys::SimulationBox &simulationBox,
        std::vector<CVSpec>   &pendingSpecs
    )
    {
        if (_canBePendingCV(spec))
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
                    _makeAtomicCVOf<DistanceCV>(spec, simulationBox)
                );
            case CVType::Angle:
                return CVPtr<Angle>(
                    _makeAtomicCVOf<AngleCV>(spec, simulationBox)
                );
            case CVType::Dihedral:
                return CVPtr<Angle>(
                    _makeAtomicCVOf<DihedralCV>(spec, simulationBox)
                );
            case CVType::GyrationRadius:
                return CVPtr<Distance>(
                    _makeAtomicCVOf<GyrationRadiusCV>(spec, simulationBox)
                );
            case CVType::VectorAngle:
                return CVPtr<Angle>(
                    _makeAtomicCVOf<VectorAngleCV>(spec, simulationBox)
                );
            case CVType::DifferenceCV: break;   // pending, handled above
        }

        std::unreachable();
    }

    /**
     * @brief Factory function to create a pending CV of the appropriate type
     * based on the CVSpec
     *
     * @details A pending CV is made of other CVs, which have to exist already.
     *
     * @param spec The specification of the collective variable
     * @param cvRegistry The registry of the CVs created so far
     * @return An instance of AnyCV representing the created collective
     * variable
     *
     * @throws exc::InternalException if the type of the CV cannot be pending
     */
    AnyCV BiasFactory::_makePendingCV(
        const CVSpec &spec,
        CVRegistry   &cvRegistry
    )
    {
        if (!_canBePendingCV(spec))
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
                return _makeCVOfCV<DifferenceCV>(spec, cvRegistry);
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
            case CVType::VectorAngle: break;   // excluded above
        }

        std::unreachable();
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
    CVRegistry BiasFactory::makeCVs(
        std::span<const CVSpec> specs,
        molsys::SimulationBox  &simulationBox
    )
    {
        CVRegistry cvs;
        cvs.reserve(specs.size());

        std::vector<CVSpec> pendingSpecs;

        for (const auto &spec : specs)
        {
            auto cv = _makeCV(spec, simulationBox, pendingSpecs);

            if (!cv.has_value())
                continue;

            _addToRegistry(cvs, spec.label, std::move(cv.value()));
        }

        if (!pendingSpecs.empty())
            _addPendingCVs(std::move(pendingSpecs), cvs);

        return cvs;
    }

    /**
     * @brief Add a CV to the registry
     *
     * @param cvs The registry to which the CV is added
     * @param label The label of the CV
     * @param cv The CV to add
     *
     * @throws exc::UserInputException if the label is already in use
     */
    void BiasFactory::_addToRegistry(
        CVRegistry    &cvs,
        const CVLabel &label,
        AnyCV        &&cv
    )
    {
        if (!cvs.emplace(label, std::move(cv)).second)
        {
            throw exc::UserInputException(
                std::format(
                    "CV label '{}' is defined more than once",
                    label.get()
                )
            );
        }
    }

    /**
     * @brief Check if all CVs a pending CV is made of are in the registry
     *
     * @param spec The specification of the pending CV
     * @param cvs The registry of the CVs created so far
     * @return true if all dependencies exist
     */
    bool BiasFactory::_dependenciesExist(
        const CVSpec     &spec,
        const CVRegistry &cvs
    )
    {
        const auto *dependency =
            std::get_if<CVofCVDependency>(&spec.dependencies);

        if (dependency == nullptr)
        {
            throw exc::InternalException(
                std::format(
                    "CV '{}': the dependencies do not name any CVs",
                    spec.label.get()
                )
            );
        }

        return std::ranges::all_of(
            dependency->cvs,
            [&cvs](const CVLabel &label) { return cvs.contains(label); }
        );
    }

    /**
     * @brief Add pending CVs to the registry
     *
     * @details A pending CV is created as soon as all the CVs it is made of
     * exist. The pending CVs are passed over until no further CV can be
     * created.
     *
     * @param pendingSpecs The list of CV specifications that are pending
     * creation
     * @param cvs The registry to which the pending CVs will be added
     *
     * @throws exc::UserInputException if a CV depends on an undefined CV or
     * the dependencies are cyclic
     */
    void BiasFactory::_addPendingCVs(
        std::vector<CVSpec> pendingSpecs,
        CVRegistry         &cvs
    )
    {
        while (!pendingSpecs.empty())
        {
            bool progress = false;

            for (auto spec = pendingSpecs.begin(); spec != pendingSpecs.end();)
            {
                if (!_dependenciesExist(*spec, cvs))
                {
                    ++spec;
                    continue;
                }

                _addToRegistry(cvs, spec->label, _makePendingCV(*spec, cvs));
                spec     = pendingSpecs.erase(spec);
                progress = true;
            }

            if (!progress)
            {
                std::string unresolved;
                for (const auto &spec : pendingSpecs)
                {
                    unresolved +=
                        (unresolved.empty() ? "" : ", ") + spec.label.get();
                }

                throw exc::UserInputException(
                    std::format(
                        "CV dependencies cannot be resolved for: {} (a "
                        "dependency is not defined or the dependencies are "
                        "cyclic)",
                        unresolved
                    )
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
    std::unique_ptr<Bias> BiasFactory::makeBias(
        const BiasSpec   &spec,
        const CVRegistry &cvs
    )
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
                    throw exc::UserInputException(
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

    /**
     * @brief construct a CV of concrete type CV from resolved atoms
     *
     * @details CV::nAtoms is the number of constructor arguments, one
     * Atom* each
     */
    template <IsSimpleCV CV>
    std::unique_ptr<CV> BiasFactory::_makeAtomicCVOf(
        const CVSpec          &spec,
        molsys::SimulationBox &simulationBox
    )
    {
        const auto &atomIndices = getAtomIndices(spec);

        _checkNumberOfAtoms(spec, atomIndices.size());

        const auto atoms = _resolveAtoms(spec, atomIndices, simulationBox);

        return std::make_unique<CV>(spec.label, spec.settings, atoms);
    }

    /**
     * @brief the number of atoms has to match the type of the CV
     *
     * @details The CV file reader checks the number of atoms already, so a
     * wrong number is an internal error here.
     *
     * @throws exc::InternalException if the number of atoms is not allowed
     */
    void BiasFactory::_checkNumberOfAtoms(
        const CVSpec &spec,
        std::size_t   nAtoms
    )
    {
        const auto restrictions = getCVAtomsRestrictions(spec.type);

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
     * @brief resolve global atom indices to atoms of the box
     *
     * @details SimulationBox keeps one flat atom list in global order
     * (the molecules hold consecutive slices of it), so this is a plain
     * indexed lookup. The range check mirrors the one in
     * SimulationBox::findMoleculeByGlobalAtomIndex but names the CV.
     */
    std::vector<molsys::Atom *> BiasFactory::_resolveAtoms(
        const CVSpec                       &spec,
        const std::vector<GlobalAtomIndex> &atomIndices,
        molsys::SimulationBox              &simulationBox
    )
    {
        auto &atoms{simulationBox.get_atoms()};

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

            resolved.emplace_back(&atoms[index.get()]);
        }

        return resolved;
    }

    /**
     * @brief construct a CV of CV from resolved dependent CVs
     *
     * @details CV::nDependentCVs is the number of constructor arguments,
     * one dependent CV each
     */
    template <template <typename> class CVTemplate>   // e.g. DifferenceCV
    AnyCV BiasFactory::_makeCVOfCV(
        const CVSpec     &spec,
        const CVRegistry &registry
    )
    {
        const auto *dependency =
            std::get_if<CVofCVDependency>(&spec.dependencies);

        if (dependency == nullptr)
        {
            throw exc::InternalException(
                std::format(
                    "CV '{}': the dependencies do not name any CVs",
                    spec.label.get()
                )
            );
        }

        constexpr auto nDependentCVs = CVTemplate<Distance>::nDependentCVs;

        if (dependency->cvs.size() != nDependentCVs)
        {
            throw exc::UserInputException(
                std::format(
                    "CV '{}': expected {} dependent CVs, got {}",
                    spec.label.get(),
                    nDependentCVs,
                    dependency->cvs.size()
                )
            );
        }

        std::vector<const AnyCV *> resolvedCVs;
        resolvedCVs.reserve(dependency->cvs.size());

        for (const auto &cvLabel : dependency->cvs)
        {
            if (!registry.contains(cvLabel))
            {
                throw exc::UserInputException(
                    std::format(
                        "CV '{}': dependent CV '{}' does not exist in the "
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
                        spec.settings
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
    bool BiasFactory::_canBePendingCV(const CVSpec &spec)
    {
        switch (spec.type)
        {
            case CVType::DifferenceCV: return true;
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
            case CVType::VectorAngle: return false;
        }

        std::unreachable();
    }
}   // namespace cv
