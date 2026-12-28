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

#include "input/cvFileReader/biasSection.hpp"

#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/utils.hpp"
#include "stringUtilities.hpp"

namespace input::cv
{
    /**
     * Constructor for BiasSection.
     *
     * @param fileName The name of the file being processed.
     * @param registry Reference to the BiasSpecManager registry.
     */
    BiasSection::BiasSection(std::string fileName, RawBiasSpecManager &registry)
        : BeginEndSection<ExceptionType::CVFileError>(std::move(fileName)),
          _registry(registry)
    {
    }

    /**
     * Returns the title of the section.
     *
     * @return The title of the section as a string.
     */
    std::string BiasSection::getTitle() const { return "bias"; }

    /**
     * @brief Processes a section of the bias input file.
     *
     * This function parses and validates the contents of a bias section
     * line, and delegates the handling of specific bias types to their
     * respective parsing functions.
     *
     * @param lineElements The elements of the line being processed.
     * @param lineNumber The line number in the input file.
     */
    void BiasSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Empty line encountered in bias section at line {}",
                    lineNumber
                )
            );
        }

        const auto biasOpt =
            BiasTypeMeta::from_stringCaseInsensitive(lineElements[0]);

        if (!biasOpt)
        {
            throw exc::CVFileException(
                std::format(
                    "Invalid bias type '{}' encountered in bias section at "
                    "line {}",
                    lineElements[0],
                    lineNumber
                )
            );
        }

        const auto &keyValueMap = parseKeyValueLine(
            std::vector<std::string>(
                lineElements.begin() + 1,
                lineElements.end()
            ),
            lineNumber
        );

        switch (*biasOpt)
        {
            case BiasType::Harmonic:
                _parseHarmonicBias(keyValueMap, lineNumber);
                break;
        }
    }

    /**
     * @brief Retrieves and erases a key-value pair from the map, specialized
     * for std::string.
     *
     * @param keyValueMap The map containing key-value pairs.
     * @param key The key to retrieve and erase.
     * @param context The context for error messages.
     * @param lineNumber The line number in the input file.
     * @return The value associated with the key as a string.
     */
    template <>
    std::string BiasSection::_getKeyValueAndErase(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        if (!keyValueMap.contains(key))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for {}",
                    lineNumber,
                    key,
                    context
                )
            );
        }
        auto value = keyValueMap.at(key);
        keyValueMap.erase(key);
        return value;
    }

    /**
     * @brief Retrieves and erases a key-value pair from the map, specialized
     * for double.
     *
     * @param keyValueMap The map containing key-value pairs.
     * @param key The key to retrieve and erase.
     * @param context The context for error messages.
     * @param lineNumber The line number in the input file.
     * @return The value associated with the key as a double.
     */
    template <>
    double BiasSection::_getKeyValueAndErase(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        const auto valueStr = _getKeyValueAndErase<std::string>(
            keyValueMap,
            key,
            context,
            lineNumber
        );
        try
        {
            return utilities::stringToFiniteDouble(valueStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for {}",
                    lineNumber,
                    valueStr,
                    context
                )
            );
        }
    }

    /**
     * @brief Retrieves and erases a key-value pair from the map if present,
     * specialized for double.
     *
     * @param keyValueMap The map containing key-value pairs.
     * @param key The key to retrieve and erase if present.
     * @param context The context for error messages.
     * @param lineNumber The line number in the input file.
     * @return The value associated with the key as a double if present,
     * otherwise std::nullopt.
     */
    template <>
    std::optional<double> BiasSection::_getKeyValueAndEraseIfPresent(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        if (!keyValueMap.contains(key))
        {
            return std::nullopt;
        }
        const auto valueStr = keyValueMap.at(key);
        keyValueMap.erase(key);
        try
        {
            return utilities::stringToFiniteDouble(valueStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for {}",
                    lineNumber,
                    valueStr,
                    context
                )
            );
        }
    }

    /**
     * @brief Retrieves and erases a key-value pair from the map if present,
     * specialized for size_t.
     *
     * @param keyValueMap The map containing key-value pairs.
     * @param key The key to retrieve and erase if present.
     * @param context The context for error messages.
     * @param lineNumber The line number in the input file.
     * @return The value associated with the key as a size_t if present,
     * otherwise std::nullopt.
     */
    template <>
    std::optional<size_t> BiasSection::_getKeyValueAndEraseIfPresent(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        if (!keyValueMap.contains(key))
        {
            return std::nullopt;
        }
        const auto valueStr = keyValueMap.at(key);
        keyValueMap.erase(key);
        try
        {
            return utilities::stringToFiniteSizeT(valueStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for {}",
                    lineNumber,
                    valueStr,
                    context
                )
            );
        }
    }

    /**
     * @brief Parses a harmonic bias specification from the key-value map.
     *
     * This function extracts the required parameters for a harmonic bias
     * from the provided key-value map, validates them, and registers the
     * bias with the internal registry.
     *
     * @param keyValueMap The map containing key-value pairs for the bias.
     * @param lineNumber The line number in the input file.
     */
    void BiasSection::_parseHarmonicBias(
        std::unordered_map<std::string, std::string> keyValueMap,
        size_t                                       lineNumber
    ) const
    {
        const auto *context = "harmonic bias";
        const auto  cvLabel = CVLabel{_getKeyValueAndErase<std::string>(
            keyValueMap,
            "cv",
            context,
            lineNumber
        )};

        const auto target = _getKeyValueAndErase<double>(
            keyValueMap,
            "target",
            context,
            lineNumber
        );

        const auto forceConstant =
            _getKeyValueAndErase<double>(keyValueMap, "k", context, lineNumber);

        if (forceConstant < 0.0)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: the force constant k of a harmonic bias must "
                    "not be negative, got {}",
                    lineNumber,
                    forceConstant
                )
            );
        }

        const auto steered =
            _parseSteeredBiasAddons(keyValueMap, context, lineNumber);

        if (!keyValueMap.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: unexpected keys found in harmonic bias "
                    "specification: {}",
                    lineNumber,
                    utilities::toString(keyValueMap)
                )
            );
        }

        _registry->add(
            RawHarmonicSpec{
                .cv            = cvLabel,
                .target        = target,
                .k             = forceConstant,
                .lineNumber    = lineNumber,
                .steeredAddons = steered
            }
        );
    }

    /**
     * @brief Parses the steered bias addons from the key-value map.
     *
     * This function checks for the presence of 'end' and 'steps' keys in the
     * key-value map and validates their values. It ensures that both keys are
     * specified together and that 'steps' is at least 1.
     *
     * @param keyValueMap The map containing key-value pairs for the bias.
     * @param originalContext The original context string for error messages.
     * @param lineNumber The line number in the input file.
     * @return An optional pair containing the 'end' target and 'steps' if both
     *         are specified, otherwise std::nullopt.
     */
    std::optional<std::pair<double, size_t>> BiasSection::
        _parseSteeredBiasAddons(
            std::unordered_map<std::string, std::string> &keyValueMap,
            const std::string                            &originalContext,
            size_t                                        lineNumber
        ) const
    {
        const auto context = originalContext + " (steered bias addons)";

        const auto endTargetOptional = _getKeyValueAndEraseIfPresent<double>(
            keyValueMap,
            "end",
            context,
            lineNumber
        );

        const auto steps = _getKeyValueAndEraseIfPresent<size_t>(
            keyValueMap,
            "steps",
            context,
            lineNumber
        );

        if (!endTargetOptional.has_value() && !steps.has_value())
        {
            return std::nullopt;
        }

        if (endTargetOptional.has_value() && !steps.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: 'end' specified without 'steps' in steered bias "
                    "addons",
                    lineNumber
                )
            );
        }

        if (!endTargetOptional.has_value() && steps.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: 'steps' specified without 'end' in steered bias "
                    "addons",
                    lineNumber
                )
            );
        }

        if (steps.value() < 1)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: 'steps' must be at least 1 in steered bias "
                    "addons",
                    lineNumber
                )
            );
        }

        return std::make_pair(endTargetOptional.value(), steps.value());
    }
}   // namespace input::cv
