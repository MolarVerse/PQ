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

#include "input/cvFileReader/cvFileCvsSection.hpp"

#include <algorithm>
#include <unordered_map>

#include "cvs/cvInfo/cvValueInfo.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/rawCvSpecManager.hpp"
#include "input/cvFileReader/utils.hpp"
#include "strongTypes.hpp"

namespace input::cv
{
    /**
     * @brief Parses the dependent CVs for a given raw CV specification.
     *
     * This function takes a raw CV specification and a string containing
     * dependent CV names separated by commas. It splits the string,
     * converts each name to a CVLabel, and updates the raw CV's dependent
     * CVs accordingly.
     *
     * @param rawCV The raw CV specification to update with dependent CVs.
     * @param value The string containing dependent CV names, separated by
     * commas.
     */
    void CVFileCvsSection::parseDependentCVs(
        RawCVSpec         &rawCV,
        const std::string &value
    )
    {
        std::vector<CVLabel> dependentCVNames;
        std::stringstream    stream(value);
        std::string          name;

        while (std::getline(stream, name, ','))
        {
            if (!name.empty())
                dependentCVNames.emplace_back(name);
        }

        rawCV.dependentCVs.setByUser(dependentCVNames);
    }

    /**
     * @brief Checks the dependent CVs for a given raw CV specification.
     *
     * This function performs various checks on the dependent CVs associated
     * with a raw CV, including verifying the number of dependent CVs and
     * ensuring that each dependent CV exists in the registry.
     *
     * @param rawCV The raw CV specification to check.
     * @param registry The registry containing all known raw CV specifications.
     */
    void CVFileCvsSection::checkDependentCVs(
        const RawCVSpec        &rawCV,
        const RawCVSpecManager &registry
    )
    {
        switch (rawCV.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
                if (rawCV.dependentCVs.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: dependent CVs specified for CV {} of "
                            "type {} where it is not applicable",
                            rawCV.lineNumber,
                            rawCV.label.get(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                break;
            case CVType::DifferenceCV:
                if (!rawCV.dependentCVs.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: dependent CVs not specified for CV {} "
                            "of type {} where it is required",
                            rawCV.lineNumber,
                            rawCV.label.get(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                _checkNumberOfDependentCVs(rawCV, rawCV.dependentCVs.get());
                _checkDependentCVs(rawCV, rawCV.dependentCVs.get(), registry);
                break;
        }
    }

    /**
     * @brief Resolves the value types for all CVs in the registry.
     *
     * This function iterates over all raw CV specifications in the registry
     * and determines their corresponding value types, taking into account
     * dependencies between CVs.
     *
     * @param registry The registry containing all known raw CV specifications.
     * @return std::unordered_map<CVLabel, ::cv::CVValueInfo> A mapping from CV
     * labels to their resolved value types.
     */
    std::unordered_map<CVLabel, ::cv::CVValueInfo> CVFileCvsSection::
        resolveValueTypes(const RawCVSpecManager &registry)
    {
        std::unordered_map<CVLabel, ::cv::CVValueInfo>
                             done;   // finished CVs and their value type
        std::vector<CVLabel> path;   // current chain

        for (const auto &rawCV : registry.getCVs())
        {
            _resolveValueType(rawCV, registry, done, path);
        }
        return done;
    }

    /**
     * @brief Recursively resolves the value type for a single raw CV.
     *
     * This function determines the value type of the given raw CV by
     * considering its dependencies and combining their value types.
     *
     * @param rawCV The raw CV specification to resolve.
     * @param registry The registry containing all known raw CV specifications.
     * @param done A mapping of already resolved CVs to their value types.
     * @param path The current chain of CVs being resolved, used to detect
     * cycles.
     */
    // NOLINTNEXTLINE(misc-no-recursion):
    void CVFileCvsSection::_resolveValueType(
        const RawCVSpec                                &rawCV,
        const RawCVSpecManager                         &registry,
        std::unordered_map<CVLabel, ::cv::CVValueInfo> &done,
        std::vector<CVLabel>                           &path
    )
    {
        if (done.contains(rawCV.label))
        {
            return;
        }   // finished (shared input)

        if (std::ranges::contains(
                path,
                rawCV.label
            ))   // reached again while in progress
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: the CV '{}' depends on itself: {}",
                    rawCV.lineNumber,
                    rawCV.label.get(),
                    _formatCycle(path, rawCV.label)
                )
            );
        }

        path.push_back(rawCV.label);

        const auto inputs = rawCV.dependentCVs.isSetBySomeone()
                                ? rawCV.dependentCVs.get()
                                : std::vector<CVLabel>{};
        for (const auto &input : inputs)
        {
            const auto *inputSpec = registry.find(input);
            if (inputSpec == nullptr)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: the CV '{}' uses '{}', which is not defined "
                        "in the section CVS",
                        rawCV.lineNumber,
                        rawCV.label.get(),
                        input.get()
                    )
                );
            }
            _resolveValueType(*inputSpec, registry, done, path);
        }

        path.pop_back();
        done.emplace(
            rawCV.label,
            _combineValueTypes(rawCV, inputs, done)
        );   // inputs are finished
    }

    /**
     * @brief Combines the value types of the input CVs to determine the value
     * type of the current CV.
     *
     * This function checks the value types of the input CVs and ensures they
     * are consistent. If the current CV has a direct value type, it is
     * returned. Otherwise, the value type is inferred from the inputs.
     *
     * @param rawCV The raw CV specification for which to combine value types.
     * @param inputs The list of input CV labels.
     * @param done A mapping of already resolved CVs to their value types.
     * @return ::cv::CVValueInfo The resolved value type for the current CV.
     */
    ::cv::CVValueInfo CVFileCvsSection::_combineValueTypes(
        const RawCVSpec                                      &rawCV,
        const std::vector<CVLabel>                           &inputs,
        const std::unordered_map<CVLabel, ::cv::CVValueInfo> &done
    )
    {
        if (const auto valueType = ::cv::CVValueInfo::create(rawCV.type))
            return *valueType;

        auto cvValueInfo = done.at(inputs.front());
        // Mark the CV as signed because it is derived from other CVs, which
        // implies it can take both positive and negative values.
        cvValueInfo.isSigned = true;

        for (const auto &input : inputs)
        {
            if (done.at(input).valueType != cvValueInfo.valueType)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: the CV '{}' combines CVs of different kinds: "
                        "'{}' and '{}'",
                        rawCV.lineNumber,
                        rawCV.label.get(),
                        inputs.front().get(),
                        input.get()
                    )
                );
            }

            if (done.at(input).isPeriodic != cvValueInfo.isPeriodic)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: the CV '{}' combines CVs with different "
                        "periodicity: "
                        "'{}' and '{}'",
                        rawCV.lineNumber,
                        rawCV.label.get(),
                        inputs.front().get(),
                        input.get()
                    )
                );
            }
        }
        return cvValueInfo;
    }

    /**
     * @brief Formats a cycle of CV dependencies for error reporting.
     *
     * @param path The current path of CV labels being traversed.
     * @param label The CV label where the cycle was detected.
     * @return A string representation of the cycle.
     */
    std::string CVFileCvsSection::_formatCycle(
        const std::vector<CVLabel> &path,
        const CVLabel              &label
    )
    {
        std::string cycle;
        bool        found = false;
        for (const auto &subPath : path)
        {
            if (subPath == label)
                found = true;
            if (found)
            {
                if (!cycle.empty())
                    cycle += " -> ";
                cycle += subPath.get();
            }
        }
        if (!cycle.empty())
            cycle += " -> " + label.get();

        return cycle;
    }

    /**
     * @brief Checks the number of dependent CVs for a given raw CV
     * specification.
     *
     * This function verifies that the number of dependent CVs specified for a
     * raw CV matches the expected count based on the CV type. It throws an
     * exception if the number of dependent CVs is incorrect.
     *
     * @param rawCV The raw CV specification to check.
     * @param dependentCVNames The list of dependent CV names to validate.
     */
    void CVFileCvsSection::_checkNumberOfDependentCVs(
        const RawCVSpec            &rawCV,
        const std::vector<CVLabel> &dependentCVNames
    )
    {
        switch (rawCV.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
                throw exc::CVFileException(
                    std::format(
                        "Line {}: dependent CVs specified for CV {} of "
                        "type {} where it is not applicable",
                        rawCV.lineNumber,
                        rawCV.label.get(),
                        CVTypeMeta::toString(rawCV.type)
                    )
                );
                break;
            case CVType::DifferenceCV:
                if (dependentCVNames.size() != 2)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: dependent CVs for CV {} of type {} must "
                            "contain exactly 2 entries",
                            rawCV.lineNumber,
                            rawCV.label.get(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                break;
        }
    }

    /**
     * @brief Checks the existence of dependent CVs in the registry for a given
     * raw CV.
     *
     * This function iterates through the list of dependent CV names and
     * verifies that each one exists in the provided registry. It throws an
     * exception if any dependent CV is not found.
     *
     * @param rawCV The raw CV specification to check.
     * @param dependentCVNames The list of dependent CV names to validate.
     * @param registry The registry containing all known raw CV specifications.
     */
    void CVFileCvsSection::_checkDependentCVs(
        const RawCVSpec            &rawCV,
        const std::vector<CVLabel> &dependentCVNames,
        const RawCVSpecManager     &registry
    )
    {
        std::vector<CVLabel> visitedCVs;
        for (const auto &cvName : dependentCVNames)
        {
            if (!registry.contains(cvName))
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: dependent CV {} for CV {} of type {} not "
                        "found in registry",
                        rawCV.lineNumber,
                        cvName.get(),
                        rawCV.label.get(),
                        CVTypeMeta::toString(rawCV.type)
                    )
                );
            }
            if (std::ranges::find(visitedCVs, cvName) != visitedCVs.end())
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: dependent CV {} for CV {} of type {} is "
                        "specified multiple times",
                        rawCV.lineNumber,
                        cvName.get(),
                        rawCV.label.get(),
                        CVTypeMeta::toString(rawCV.type)
                    )
                );
            }
            visitedCVs.push_back(cvName);
        }
    }

}   // namespace input::cv
