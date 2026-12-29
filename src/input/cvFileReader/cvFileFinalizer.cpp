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
#include "cvs/cvInfo/steerProtocol.hpp"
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

        _finalizeBiases(biasRegistry, valueTypes, biasSpecManager);
    }

    /**
     * @brief Finalizes the bias specifications based on the resolved CVs.
     *
     * This function processes the raw bias specifications and generates the
     * finalized bias specifications, taking into account the resolved value
     * types of the CVs.
     *
     * @param biasRegistry The manager containing all known raw bias
     * specifications.
     * @param valueTypes The resolved value types for all CVs.
     * @param biasSpecManager The manager to store finalized bias
     * specifications.
     */
    void CVFileFinalizer::_finalizeBiases(
        const RawBiasSpecManager                             &biasRegistry,
        const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
        ::cv::BiasSpecManager                                &biasSpecManager
    )
    {
        for (const auto &bias : biasRegistry.getSpecs())
        {
            std::visit(
                [&](const auto &arg)
                {
                    using T = std::decay_t<decltype(arg)>;
                    static_assert(
                        std::is_same_v<T, RawHarmonicSpec>,
                        "a new bias type needs to be finalized here"
                    );

                    const auto valueInfo = valueTypes.find(arg.cv);

                    if (valueInfo == valueTypes.end())
                    {
                        throw exc::CVFileException(
                            std::format(
                                "Line {}: the bias uses the CV '{}', which is "
                                "not defined in the section CVS",
                                arg.lineNumber,
                                arg.cv.get()
                            )
                        );
                    }

                    _checkTarget(arg.target, arg.lineNumber, valueInfo->second);
                    if (arg.steeredAddons.has_value())
                    {
                        _checkTarget(
                            arg.steeredAddons->target,
                            arg.lineNumber,
                            valueInfo->second
                        );
                    }

                    _addHarmonic(
                        biasSpecManager,
                        arg,
                        valueInfo->second.valueType
                    );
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
     * @param target The target value of the bias as specified in the input
     * file.
     * @param lineNumber The line number in the input file where the bias is
     * defined.
     * @param cvValueInfo The value type of the CV the bias acts on.
     */
    void CVFileFinalizer::_checkTarget(
        double                   target,
        size_t                   lineNumber,
        const ::cv::CVValueInfo &cvValueInfo
    )
    {
        switch (cvValueInfo.valueType)
        {
            case CVValueType::Distance:
            {
                if (!cvValueInfo.isSigned && target < 0.0)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: the target of a bias on a distance "
                            "must not be negative, got {}",
                            lineNumber,
                            target
                        )
                    );
                }
                break;
            }
            case CVValueType::Angle:
            {
                if (cvValueInfo.isPeriodic)
                {
                    if (target < _minPeriodicAngleTarget ||
                        target > _maxPeriodicAngleTarget)
                    {
                        throw exc::CVFileException(
                            std::format(
                                "Line {}: the target of a bias on a periodic "
                                "angle has to be between {} and {} degrees, "
                                "got {}",
                                lineNumber,
                                _minPeriodicAngleTarget,
                                _maxPeriodicAngleTarget,
                                target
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

                    if (target < angleLimits.first ||
                        target > angleLimits.second)
                    {
                        throw exc::CVFileException(
                            std::format(
                                "Line {}: the target of a bias on a "
                                "non-periodic angle has to be between {} and "
                                "{} degrees, got {}",
                                lineNumber,
                                angleLimits.first,
                                angleLimits.second,
                                target
                            )
                        );
                    }
                }
            }
        }
    }

    /**
     * @brief Creates a steer protocol for a given raw harmonic specification.
     *
     * This function generates a steer protocol based on the raw harmonic
     * specification, converting the target and steered addon values into the
     * appropriate unit system defined by the template parameter Q.
     *
     * @tparam Q The quantity type representing the unit system.
     * @param rawBiasSpec The raw harmonic specification containing the target
     * and optional steered addon information.
     * @return A steer protocol configured according to the raw harmonic
     * specification.
     */
    template <typename Q>
    cv::SteerProtocol<Q> CVFileFinalizer::_createSteerProtocol(
        const RawHarmonicSpec &rawBiasSpec
    )
    {
        const auto target = rawBiasSpec.target * Q::unit;

        auto steerProtocol = cv::SteerProtocol<Q>::fixed(target);

        if (rawBiasSpec.steeredAddons.has_value())
        {
            steerProtocol = cv::SteerProtocol<Q>{
                target,
                rawBiasSpec.steeredAddons->target * Q::unit,
                rawBiasSpec.steeredAddons->lineNumber
            };
        }

        return steerProtocol;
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
                        .k      = rawBiasSpec.k * kcal_per_mol /
                             (angstrom * angstrom),
                        .steerProtocol =
                            _createSteerProtocol<Distance>(rawBiasSpec)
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
                        .k      = rawBiasSpec.k * kcal_per_mol / (rad * rad),
                        .steerProtocol =
                            _createSteerProtocol<Angle>(rawBiasSpec)
                    }
                );
                break;
            }
        }
    }

}   // namespace input::cv
