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

#include "generalInputParser.hpp"

#include <cstdint>
#include <optional>

#include "enums/general.hpp"
#include "generalSettings.hpp"
#include "keyMetaData.hpp"
#include "keyRegistry.hpp"
#include "keyValidatorBase.hpp"
#include "rangeValidator.hpp"
#include "stringUtilities.hpp"

namespace input
{

    /**
     * @brief Construct a new Input File Parser General:: Input File Parser
     * General object
     *
     * @details following keywords are registered: 1) jobType "<string>"
     * (required)
     *
     */
    GeneralInputParser::GeneralInputParser(GeneralSettings &generalSettings)
        : _generalSettings(generalSettings)
    {
        addIgnoreRestartVersionMismatchKey();
        addJobTypeKey();
        addDimensionalityKey();
        addFloatingPointTypeKey();
        addRandomSeedKey();
    }

    /**
     * @brief Adds the ignore_restart_version_mismatch key to the input parser
     *
     * @details This key allows the user to specify whether to ignore restart
     * version mismatches. The value should be a boolean (true or false).
     */
    void GeneralInputParser::addIgnoreRestartVersionMismatchKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "ignore_restart_version_mismatch",
            .title = "Ignore Restart Version Mismatch",
            .description =
                "Specifies whether to ignore restart version mismatches",
            .errorMessage = "Invalid value for ignore_restart_version_mismatch"
        };

        const auto setValue = [this](bool value)
        { _generalSettings->set_ignoreRestartVersionMismatchByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{.metadata = metaData, .onSet = setValue}
        );
    }

    /**
     * @brief Adds the ignore_restart_version_mismatch key to the input parser
     *
     * @details This key allows the user to specify whether to ignore restart
     * version mismatches. The value should be a boolean (true or false).
     */
    void GeneralInputParser::addIgnoreRestartVersionMismatchKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "ignore_restart_version_mismatch",
            .title = "Ignore Restart Version Mismatch",
            .description =
                "Specifies whether to ignore restart version mismatches",
            .errorMessage = "Invalid value for ignore_restart_version_mismatch"
        };

        const auto setValue = [this](bool value)
        { _generalSettings->set_ignoreRestartVersionMismatchByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{.metadata = metaData, .onSet = setValue}
        );
    }

    /**
     * @brief Adds the jobType key to the input parser and validates its value
     */
    void GeneralInputParser::addJobTypeKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "jobType",
            .title       = "Job Type",
            .description = "Specifies the type of job to be performed",
            .errorMessage =
                "Invalid job type specified - possible values "
                "are:\n"
                "- mm-opt\n"
                "- mm-hessian\n"
                "- mm-md\n"
                "- qm-md\n"
                "- qm-rpmd\n"
                "- qmmm-md\n"
        };

        const auto setValue = [this](JobType jobType)
        { _generalSettings->set_jobTypeByUser(jobType); };

        getRegistry().registerKey(
            KeyRegistry<JobType>{.metadata = metaData, .onSet = setValue}
        );
    }

    void GeneralInputParser::addDimensionalityKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "dim",
            .title = "Dimensionality",
            .description =
                "Specifies the dimensionality of the simulation (3 or 3d)",
            .errorMessage = "Dimensionality must be 3 or 3d",
            .lifecycle    = deprecate(
                {.deprecatedSince = v1_1_0,
                    .removedIn       = v2_0_0,
                    .message = "Since this key is only possible to be used for "
                                  "3-dimensional simulations, it will be removed in "
                                  "future versions"}
            )
        };

        auto customParser = [](std::string_view value) -> std::optional<size_t>
        {
            auto lowerValue = utilities::toLowerCopy(value);
            std::erase(lowerValue, 'd');
            const auto dimensionality = utilities::stringToInt(lowerValue);

            // at the moment only 3-dimensional simulations are supported
            if (dimensionality == 3)
                return static_cast<size_t>(dimensionality);

            return std::nullopt;
        };

        const auto setValue = [](size_t /*value*/)
        {
            // do nothing as this key had always only one allowed value
            // (3-dimensional) and if it would not have been three it would have
            // even be used wrong -- key will be removed with version 2.0.0
        };

        getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .customParser = customParser,
                .onSet        = setValue
            }
        );
    }

    void GeneralInputParser::addFloatingPointTypeKey()
    {
        const auto metaData = KeyMetadata{
            .name  = "floating_point_type",
            .title = "Floating Point Type",
            .description =
                "Specifies the floating point type for the simulation "
                "(float "
                "or double)"
        };

        const auto setValue = [this](FPType value)
        { _generalSettings->set_floatingPointTypeByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<FPType>{.metadata = metaData, .onSet = setValue}
        );
    }

    void GeneralInputParser::addRandomSeedKey()
    {
        const auto metaData = KeyMetadata{
            .name        = "random_seed",
            .title       = "Random Seed",
            .description = "Specifies the random seed for the simulation"
        };

        const auto setValue = [this](std::uint_fast32_t value)
        { _generalSettings->set_randomSeedByUser(value); };

        const auto validator = RangeValidator<std::uint_fast32_t>{
            0,
            std::numeric_limits<std::uint32_t>::max()
        };

        getRegistry().registerKey(
            KeyRegistry<std::uint_fast32_t>{
                .metadata   = metaData,
                .onSet      = setValue,
                .validators = {makeShared(validator)},
            }
        );
    }

}   // namespace input
