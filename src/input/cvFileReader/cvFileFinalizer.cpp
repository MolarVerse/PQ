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

#include "input/cvFileReader/cvFileFinalizer.hpp"

#include <variant>

#include "cvs/bias/biasSpec.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "cvs/cvInfo/cvSpec.hpp"
#include "cvs/cvInfo/cvSpecManager.hpp"
#include "cvs/cvInfo/cvValueInfo.hpp"
#include "input/cvFileReader/cvFileAtomsSection.hpp"
#include "input/cvFileReader/cvFileCvsSection.hpp"
#include "input/cvFileReader/cvFileMassWeightedSection.hpp"
#include "input/cvFileReader/rawCvSpecManager.hpp"
#include "input/cvFileReader/utils.hpp"
#include "units/units.hpp"

namespace input::cv
{

    namespace
    {
        /**
         * @brief Constructs the CVSettings object for the given raw CV
         * specification.
         *
         * This function generates the appropriate CVSettings based on the type
         * of the CV and its associated atom indices.
         *
         * @param rawCVSpec The raw CV specification.
         * @return The constructed CVSettings object.
         */
        ::cv::CVSettings makeCVSettings(const RawCVSpec &rawCVSpec)
        {
            switch (rawCVSpec.type)
            {
                case CVType::GyrationRadius:
                    return ::cv::MassWeightedSettings{
                        rawCVSpec.massWeighted.get()
                    };
                case CVType::DifferenceCV:
                case CVType::Distance:
                case CVType::Angle:
                case CVType::Dihedral: return std::monostate{};
            }

            std::unreachable();
        }

        /**
         * @brief Constructs the CVDependencies object for the given raw CV
         * specification.
         *
         * This function generates the appropriate CVDependencies based on the
         * type of the CV and its associated atom indices or dependent CVs.
         *
         * @param rawCVSpec The raw CV specification.
         * @return The constructed CVDependencies object.
         */
        ::cv::CVDependencies makeCVDependencies(const RawCVSpec &rawCVSpec)
        {
            switch (rawCVSpec.type)
            {
                case CVType::GyrationRadius:
                case CVType::Distance:
                case CVType::Angle:
                case CVType::Dihedral:
                    return ::cv::AtomicCVDependency{rawCVSpec.atoms.get()};
                case CVType::DifferenceCV:
                    return ::cv::CVofCVDependency{rawCVSpec.dependentCVs.get()};
            }

            std::unreachable();
        }

    }   // namespace

    /**
     * @brief Finds the value info of the CV a bias acts on.
     *
     * @details The CV is either defined in the file that is read or was
     * defined by an earlier read, which is only known by the CV spec manager.
     *
     * @return std::nullopt if no CV with the label exists
     */
    // NOLINTNEXTLINE(misc-no-recursion)
    std::optional<::cv::CVValueInfo> CVFileFinalizer::_findValueInfo(
        const CVLabel                                        &label,
        const RawCVSpecManager                               &registry,
        const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
        const ::cv::CVSpecManager                            &cvSpecManager
    )
    {
        if (registry.find(label) != nullptr)
        {
            return valueTypes.at(label);
        }

        const auto spec = cvSpecManager.getCVSpec(label);
        if (!spec.has_value())
        {
            return std::nullopt;
        }

        if (const auto valueInfo = ::cv::CVValueInfo::create(spec->type))
        {
            return valueInfo;
        }

        // a CV of CVs has the value type of its dependent CVs
        const auto *dependencies =
            std::get_if<::cv::CVofCVDependency>(&spec->dependencies);
        if (dependencies == nullptr || dependencies->cvs.empty())
        {
            return std::nullopt;
        }

        auto info = _findValueInfo(
            dependencies->cvs.front(),
            registry,
            valueTypes,
            cvSpecManager
        );

        if (info.has_value())
            info->isSigned = true;

        return info;
    }

    /**
     * @brief Finalizes the CV and bias specifications.
     *
     * This function processes the raw CV and bias specifications, performs
     * necessary checks, constructs the corresponding CVSettings, and adds
     * them to the respective managers.
     *
     * @param registry The manager containing raw CV specifications.
     * @param biasRegistry The manager containing raw bias specifications.
     * @param cvSpecManager The manager to store finalized CV specifications.
     * @param biasSpecManager The manager to store finalized bias
     * specifications.
     */
    void CVFileFinalizer::finalize(
        const RawCVSpecManager   &registry,
        const RawBiasSpecManager &biasRegistry,
        ::cv::CVSpecManager      &cvSpecManager,
        ::cv::BiasSpecManager    &biasSpecManager
    )
    {
        // the checks complete the specs, e.g. by defaults of the system
        auto rawCVSpecs = registry.getCVs();

        for (auto &rawCVSpec : rawCVSpecs)
        {
            CVFileAtomsSection::checkAtoms(rawCVSpec);
            CVFileMassWeightedSection::checkMassWeighting(rawCVSpec);
            CVFileCvsSection::checkDependentCVs(rawCVSpec, registry);
        }

        const auto valueTypes =
            CVFileCvsSection::resolveValueTypes(registry);   // whole-file check

        for (const auto &rawCVSpec : rawCVSpecs)
        {
            if (cvSpecManager.getCVSpec(rawCVSpec.label).has_value())
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: CV with label '{}' already exists in "
                        "registry",
                        rawCVSpec.lineNumber,
                        rawCVSpec.label.get()
                    )
                );
            }

            cvSpecManager.addCVSpec(
                ::cv::CVSpec{
                    .label        = rawCVSpec.label,
                    .type         = rawCVSpec.type,
                    .settings     = makeCVSettings(rawCVSpec),
                    .dependencies = makeCVDependencies(rawCVSpec)
                }
            );
        }

        _finalizeBiases(
            registry,
            biasRegistry,
            valueTypes,
            cvSpecManager,
            biasSpecManager
        );
    }

    /**
     * @brief Finalizes the bias specifications based on the CV and bias
     * registries.
     *
     * This function processes the raw CV and bias specifications and generates
     * the finalized bias specifications, taking into account the resolved value
     * types of the CVs.
     *
     * @param registry The manager containing all known raw CV specifications.
     * @param biasRegistry The manager containing all known raw bias
     * specifications.
     * @param valueTypes The resolved value types for all CVs.
     * @param biasSpecManager The manager to store finalized bias
     * specifications.
     */
    void CVFileFinalizer::_finalizeBiases(
        const RawCVSpecManager                               &registry,
        const RawBiasSpecManager                             &biasRegistry,
        const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
        const ::cv::CVSpecManager                            &cvSpecManager,
        ::cv::BiasSpecManager                                &biasSpecManager
    )
    {
        const auto &biases = biasRegistry.getSpecs();

        for (const auto &bias : biases)
        {
            std::visit(
                [&](auto &&arg)
                {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr (std::is_same_v<T, RawHarmonicSpec>)
                    {
                        const auto valueInfo = _findValueInfo(
                            arg.cv,
                            registry,
                            valueTypes,
                            cvSpecManager
                        );
                        if (valueInfo.has_value())
                        {
                            _checkTarget(arg, valueInfo.value());

                            _addHarmonic(
                                biasSpecManager,
                                arg,
                                valueInfo->valueType
                            );
                        }
                        else
                        {
                            throw exc::CVFileException(
                                std::format(
                                    "Line {}: the bias uses the CV '{}', which "
                                    "is not defined in the section CVS",
                                    arg.lineNumber,
                                    arg.cv.get()
                                )
                            );
                        }
                    }
                },
                bias
            );
        }
    }

    /**
     * @brief Checks that a CV can reach the target of its bias.
     *
     * @details The bias section can precede the section of the CVs, so the type
     * of the CV is only known after both sections are read. Dihedrals accept
     * both common conventions, -180 to 180 and 0 to 360 degrees.
     *
     * @param bias The bias with the target as given in the file.
     * @param type The type of the CV the bias acts on.
     */
    void input::cv::CVFileFinalizer::_checkTarget(
        const RawHarmonicSpec   &bias,
        const ::cv::CVValueInfo &cvValueInfo
    )
    {
        switch (cvValueInfo.valueType)
        {
            case CVValueType::Distance:
            {
                if (!cvValueInfo.isSigned && bias.target < 0.0)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: the target of a bias on a distance "
                            "must not be negative, got {}",
                            bias.lineNumber,
                            bias.target
                        )
                    );
                }
                break;
            }
            case CVValueType::Angle:
            {
                if (cvValueInfo.isPeriodic)
                {
                    if (bias.target < _minDihedralTarget ||
                        bias.target > _maxDihedralTarget)
                    {
                        throw exc::CVFileException(
                            std::format(
                                "Line {}: the target of a bias on a periodic "
                                "angle has to be between {} and {} degrees, "
                                "got {}",
                                bias.lineNumber,
                                _minDihedralTarget,
                                _maxDihedralTarget,
                                bias.target
                            )
                        );
                    }
                }
                else
                {
                    const auto angleLimits =
                        cvValueInfo.isSigned
                            ? std::pair{-_maxAngleTarget, _maxAngleTarget}
                            : std::pair{0.0, _maxAngleTarget};

                    if (bias.target < angleLimits.first ||
                        bias.target > angleLimits.second)
                    {
                        throw exc::CVFileException(
                            std::format(
                                "Line {}: the target of a bias on a "
                                "non-periodic angle has to be between {} and "
                                "{} degrees, got {}",
                                bias.lineNumber,
                                angleLimits.first,
                                angleLimits.second,
                                bias.target
                            )
                        );
                    }
                }
            }
        }
    }

    /**
     * @brief Adds a harmonic bias specification to the bias spec manager.
     *
     * This function converts the raw harmonic specification into the
     * appropriate unit system and adds it to the bias specification manager
     * based on the CV type.
     *
     * @param biasSpecManager The manager responsible for handling bias
     * specifications.
     * @param rawBiasSpec The raw harmonic specification to be added.
     * @param cvType The type of collective variable (CV) associated with
     * the harmonic specification.
     */
    void CVFileFinalizer::_addHarmonic(
        ::cv::BiasSpecManager &biasSpecManager,
        const RawHarmonicSpec &rawBiasSpec,
        CVValueType            cvType
    )
    {
        switch (cvType)
        {
            case CVValueType::Distance:
            {
                biasSpecManager.add(
                    ::cv::HarmonicSpec<Distance>{
                        .cv     = rawBiasSpec.cv,
                        .target = rawBiasSpec.target * angstrom,
                        .k =
                            rawBiasSpec.k * kcal_per_mol / (angstrom * angstrom)
                    }
                );
                break;
            }
            case CVValueType::Angle:
            {
                biasSpecManager.add(
                    ::cv::HarmonicSpec<Angle>{
                        .cv     = rawBiasSpec.cv,
                        .target = rawBiasSpec.target * deg,
                        .k      = rawBiasSpec.k * kcal_per_mol / (rad * rad)
                    }
                );
                break;
            }
        }
    }

}   // namespace input::cv
