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

#ifndef INPUT__INPUT_FILE_PARSER__INPUT_CONVERTER_TPP
#define INPUT__INPUT_FILE_PARSER__INPUT_CONVERTER_TPP

#include <charconv>
#include <cmath>
#include <concepts>
#include <mstd/string.hpp>
#include <sstream>

#include "inputConverter.hpp"
#include "stringUtilities.hpp"

namespace input
{
    /**
     * @brief attempts to parse an integral value from a raw input-file token
     *
     * @param raw the raw input-file token
     * @return an optional containing the parsed value if successful,
     *         std::nullopt otherwise
     */
    template <std::integral T>
    requires(!std::same_as<T, bool>)
    static std::optional<T> _tryParse(std::string_view raw)
    {
        if (!raw.empty() && raw.front() == '+')
            raw.remove_prefix(1);

        T          value{};
        const auto result =
            std::from_chars(raw.data(), raw.data() + raw.size(), value);

        if (result.ec != std::errc{} || result.ptr != raw.data() + raw.size())
            return std::nullopt;

        return value;
    }

    /**
     * @brief attempts to parse a signed integral value from a raw input-file
     * token
     *
     * @param raw the raw input-file token
     * @return an optional containing the parsed value if successful,
     *         std::nullopt otherwise
     */
    template <std::signed_integral T>
    requires(!std::same_as<T, bool>)
    std::optional<T> Converter<T>::tryParse(std::string_view raw)
    {
        return _tryParse<T>(raw);
    }

    /**
     * @brief attempts to parse an unsigned integral value from a raw input-file
     * token
     *
     * @param raw the raw input-file token
     * @return an optional containing the parsed value if successful,
     *         std::nullopt otherwise
     */
    template <std::unsigned_integral T>
    requires(!std::same_as<T, bool>)
    std::optional<T> Converter<T>::tryParse(std::string_view raw)
    {
        return _tryParse<T>(raw);
    }

    /**
     * @brief attempts to parse an enum value from a raw input-file token
     *
     * @param raw the raw input-file token
     * @return an optional containing the parsed enum value if successful,
     *         std::nullopt otherwise
     */
    template <mstd::has_enum_meta T>
    std::optional<T> Converter<T>::tryParse(std::string_view raw)
    {
        const auto rawTransformed = utilities::toLowerAndReplaceDashesCopy(raw);
        using Meta                = mstd::enum_meta_t<T>;
        return Meta::from_stringCaseInsensitive(rawTransformed);
    }

    /**
     * @brief describes the valid domain of the enum for error messages
     *
     * @return a string listing all allowed enum values
     */
    template <mstd::has_enum_meta T>
    std::string Converter<T>::describeDomain(const std::vector<T>& notAllowed)
    {
        using Meta = mstd::enum_meta_t<T>;

        const auto  names  = Meta::names();
        const auto  values = Meta::values_view();
        const auto& table  = Meta::aliases();

        std::vector<std::string> allowed;
        for (std::size_t index = 0; index < Meta::size; ++index)
        {
            const auto value = values[index];

            if (std::ranges::find(notAllowed, value) != notAllowed.end())
                continue;

            // the name of the value; every other accepted spelling (the
            // enumerator itself if a name overrides it, and the aliases)
            // follows in parentheses
            auto entry = utilities::toLowerCopy(std::string(names[index]));

            std::vector<std::string> others;
            const auto addOther = [&entry, &others](std::string_view text)
            {
                auto lower = utilities::toLowerCopy(std::string(text));

                if (lower != entry &&
                    std::ranges::find(others, lower) == others.end())
                    others.push_back(std::move(lower));
            };

            addOther(Meta::originalNames[index]);
            for (const auto& alias : table)
                if (alias.value == value)
                    addOther(alias.text);

            if (!others.empty())
                entry += " (" + mstd::join(others, ", ") + ")";

            allowed.push_back(entry);
        }

        return "Allowed values: " + mstd::join(allowed, ", ");
    }

    template <std::signed_integral T>
    requires(!std::same_as<T, bool>)
    std::string Converter<T>::describeDomain(const std::vector<T>& notAllowed)
    {
        std::string message = "Value must be an integer";

        for (const auto& value : notAllowed)
            message += ", not allowed: " + std::to_string(value);

        return message;
    }

    template <std::unsigned_integral T>
    requires(!std::same_as<T, bool>)
    std::string Converter<T>::describeDomain(const std::vector<T>& notAllowed)
    {
        std::string message = "Value must be a positive integer";

        for (const auto& value : notAllowed)
            message += ", not allowed: " + std::to_string(value);

        return message;
    }

    /**
     * @brief Constructor for ConverterBase
     *
     * @param key the key associated with the input value
     * @param raw the raw input value as a string
     */
    template <typename T>
    ConverterBase<T>::ConverterBase(std::string key, std::string raw)
        : _key(std::move(key)), _raw(std::move(raw))
    {
    }

    /**
     * @brief describes the valid domain of T for error messages
     *
     * @details falls back to a generic sentence for types without a
     * describeDomain() of their own
     *
     * @tparam T
     */
    template <typename T>
    std::string ConverterBase<T>::describeDomain(
        const std::vector<T>& notAllowed
    )
    {
        std::string message = "Value has an invalid format";
        for (const auto& value : notAllowed)
            message += std::format(", not allowed: {}", value);

        return message;
    }

    template <typename T>
    const std::string& ConverterBase<T>::_getKey() const
    {
        return _key;
    }

    template <typename T>
    const std::string& ConverterBase<T>::_getRaw() const
    {
        return _raw;
    }
    /**
     * @brief attempts to parse a dictionary from a raw input-file token
     *
     * @param raw the raw input-file token, a comma-separated list of
     * key:value pairs
     * @return an optional containing the parsed dictionary if successful,
     *         std::nullopt if a pair is malformed or has no valid value
     */
    template <DictionaryValue V>
    std::optional<std::unordered_map<std::string, V>> Converter<
        std::unordered_map<std::string, V>>::tryParse(std::string_view raw)
    {
        Dictionary result;

        std::stringstream sstream{std::string(raw)};
        std::string       item;
        while (std::getline(sstream, item, ','))
        {
            const auto separator = item.find(':');
            if (separator == std::string::npos || 0 == separator ||
                separator + 1 == item.size() ||
                item.find(':', separator + 1) != std::string::npos)
            {
                return std::nullopt;
            }

            const auto value = Converter<V>::tryParse(
                std::string_view(item).substr(separator + 1)
            );

            if (!value.has_value())
            {
                return std::nullopt;
            }

            if constexpr (std::floating_point<V>)
            {
                if (!std::isfinite(*value))
                {
                    return std::nullopt;
                }
            }

            result[item.substr(0, separator)] = *value;
        }

        return result;
    }

    /**
     * @brief describes the domain of valid dictionary inputs
     *
     * @return a string describing the domain
     */
    template <DictionaryValue V>
    std::string Converter<std::unordered_map<std::string, V>>::describeDomain(
        const std::vector<Dictionary>& /*notAllowed*/
    )
    {
        const auto prefix =
            std::string("Value must be a comma-separated list of key:value ") +
            "pairs, where the key is a string and the value ";

        if constexpr (std::floating_point<V>)
        {
            return prefix + "is a double.";
        }
        else if constexpr (std::same_as<V, std::string>)
        {
            return prefix + "is a string.";
        }
        else
        {
            return prefix + "must satisfy: " + Converter<V>::describeDomain({});
        }
    }

}   // namespace input

#endif   // INPUT__INPUT_FILE_PARSER__INPUT_CONVERTER_TPP
