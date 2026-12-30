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

#ifndef INPUT__INPUT_FILE_PARSER__INPUT_PARAM_TPP
#define INPUT__INPUT_FILE_PARSER__INPUT_PARAM_TPP

#include <concepts>
#include <mstd/type_traits.hpp>

#include "exceptions.hpp"
#include "inputConverter.hpp"
#include "inputParam.hpp"
#include "stdoutOutput.hpp"

namespace input
{
    /**
     * @brief Construct a new Input Key object
     *
     * @param registry The key registry containing metadata, default value,
     * allowed values, custom parser, on-set callback, and validator.
     */
    template <typename T>
    InputKey<T>::InputKey(const KeyRegistry<T> &registry)
        : _metadata(registry.metadata),
          _default(registry.defaultValue),
          _notAllowed(registry.notAllowed),
          _customParser(registry.customParser),
          _onSet(registry.onSet),
          _validators(registry.validators),
          _finalizer(registry.finalizer),
          _isArray(registry.isArray)
    {
    }

    /**
     * @brief Parses the input line elements and sets the value of the key.
     *
     * @param lineElements The elements of the input line.
     * @param lineNumber The line number in the input file.
     *
     * @throw exc::InputFileException if the value is invalid or violates any
     * constraints.
     */
    template <typename T>
    void InputKey<T>::parse(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        if (_metadata.lifecycle)
        {
            // should not be possible to reach this point if the key has been
            // properly defined and the input file parser is functioning
            // correctly. This check ensures that removed keys are not processed
            // further, providing an early exit with a clear error message.
            if (_metadata.lifecycle->status() == LifecycleStatus::Removed)
            {
                throw exc::InputFileException(
                    std::format(
                        "{}\n Key \"{}\" at line {} in input file has been "
                        "removed",
                        _metadata.lifecycle->message,
                        _metadata.name,
                        lineNumber
                    )
                );
            }

            if (_metadata.lifecycle->status() == LifecycleStatus::Deprecated)
            {
                const auto msg = std::format(
                    "Key \"{}\" at line {} in input file "
                    "is deprecated: {}",
                    _metadata.name,
                    lineNumber,
                    _metadata.lifecycle->message
                );
                out::StdoutOutput::writeSetupWarning(msg);
            }
        }

        const auto rawElements = std::vector<std::string>(
            lineElements.begin() + 2,
            lineElements.end()
        );
        const auto raw = mstd::join(rawElements);

        auto converter = Converter<T>(_metadata.name, raw);

        std::optional<T> parsed =
            _customParser ? _customParser(raw) : converter.tryParse(raw);

        if (!parsed)
        {
            throw exc::InputFileException(
                _metadata.errorMessage
                    ? std::format(
                          "Invalid value \"{}\" for key \"{}\" at line {} "
                          "in "
                          "input file: {}",
                          raw,
                          _metadata.name,
                          lineNumber,
                          *_metadata.errorMessage
                      )
                    : std::format(
                          "Invalid value \"{}\" for key \"{}\" at line "
                          "{} in input file. {}",
                          raw,
                          _metadata.name,
                          lineNumber,
                          converter.describeDomain(_notAllowed)
                      )
            );
        }

        if constexpr (!std::same_as<T, SelectionTag>)
        {
            if (!_notAllowed.empty() &&
                std::ranges::find(_notAllowed, *parsed) != _notAllowed.end())
            {
                throw exc::InputFileException(
                    std::format(
                        "Invalid value \"{}\" for key \"{}\" at line {} in "
                        "input file: not allowed",
                        raw,
                        _metadata.name,
                        lineNumber
                    )
                );
            }
        }

        if (!_validators.empty())
        {
            for (const auto &validator : _validators)
            {
                if (!validator->validate(*parsed))
                {
                    throw exc::InputFileException(
                        std::format(
                            "Invalid value \"{}\" for key \"{}\" at line "
                            "{} in "
                            "input file: failed validation with message {}",
                            raw,
                            _metadata.name,
                            lineNumber,
                            validator->errorMessage()
                        )
                    );
                }
            }
        }

        if (_value)
        {
            throw exc::InputFileException(
                std::format(
                    "Multiple keywords \"{}\" in input file",
                    _metadata.name
                )
            );
        }

        if (_finalizer)
            _finalizer(raw, *parsed);

        _value = std::move(parsed);

        if (_onSet)
            _onSet(*_value);
    }

    /**
     * @brief Returns the name of the input key.
     *
     * @return The name of the input key.
     */
    template <typename T>
    const std::string &InputKey<T>::name() const
    {
        return _metadata.name;
    }

    /**
     * @brief Returns whether the input key has been explicitly set.
     *
     * @return true if the input key has been set, false otherwise.
     */
    template <typename T>
    bool InputKey<T>::isSet() const
    {
        return _value.has_value();
    }

    /**
     * @brief Returns the explicitly set value of the input key, if any.
     *
     * @return The explicitly set value, or std::nullopt if not set.
     */
    template <typename T>
    const std::optional<T> &InputKey<T>::explicitValue() const
    {
        return _value;
    }

    /**
     * @brief Returns the default value of the input key, if any.
     *
     * @return The default value, or std::nullopt if not set.
     */
    template <typename T>
    const std::optional<T> &InputKey<T>::defaultValue() const
    {
        return _default;
    }

    /**
     * @brief what the rest of the program should read: explicit value
     * if given, else default
     *
     * @throw std::logic_error if neither an explicit value nor a
     * default exists
     *
     * @return The value to be used by the rest of the program.
     */
    template <typename T>
    const T &InputKey<T>::value() const
    {
        if (_value)
            return *_value;
        if (_default)
            return *_default;

        throw std::logic_error(
            std::format(
                "Key \"{}\" has neither a set value nor a default",
                _metadata.name
            )
        );
    }

    /**
     * @brief non-throwing variant for genuinely optional keys --
     * caller decides what "absent" means
     *
     * @return The explicitly set value if available, otherwise the default
     * value if available, or std::nullopt if neither is set.
     */
    template <typename T>
    std::optional<T> InputKey<T>::tryValue() const
    {
        if (_value)
            return _value;
        if (_default)
            return _default;

        return std::nullopt;
    }

    /**
     * @brief returns a human-readable description of this key,
     * including its name, title, description, current value,
     * default value, unit, and allowed values
     *
     * @return a string describing this key
     */
    template <typename T>
    std::string InputKey<T>::describe() const
    {
        std::string result =
            std::format("{} ({})", _metadata.name, _metadata.title);

        if (!_metadata.description.empty())
            result += std::format(": {}", _metadata.description);

        if (isSet())
            result += std::format(" = {}", _valueToString(*_value));
        else if (_default)
            result += std::format(" = {} (default)", _valueToString(*_default));
        else
            result += " = <unset>";

        if (_metadata.unit && !_metadata.unit->empty())
            result += std::format(" [{}]", *_metadata.unit);

        if (!_notAllowed.empty())
        {
            std::string notAllowedStr;
            for (size_t i = 0; i < _notAllowed.size(); ++i)
            {
                if (i != 0)
                    notAllowedStr += ", ";
                notAllowedStr += _valueToString(_notAllowed[i]);
            }
            result += std::format(" [not allowed: {}]", notAllowedStr);
        }

        return result;
    }

    /**
     * @brief clears the current value of the input key
     *
     * This function resets the current value, effectively marking the key
     * as unset.
     */
    template <typename T>
    void InputKey<T>::clearValue()
    {
        _value.reset();
    }

    /**
     * @brief converts a value of type T to a string representation
     *
     * @param value the value to convert
     * @return a string representation of the value
     */
    template <typename T>
    std::string InputKey<T>::_valueToString(const T &value)
    {
        if constexpr (mstd::has_enum_meta<T>)
            return mstd::enum_meta_t<T>::toString(value);
        else if constexpr (std::same_as<T, bool>)
            return value ? "true" : "false";
        else if constexpr (std::same_as<T, mstd::RegularFile>)
            return value.fileName();
        else if constexpr (requires { typename T::mapped_type; })
        {
            std::string result = "{";
            size_t      count  = 0;
            for (const auto &pair : value)
            {
                if (count != 0)
                    result += ", ";
                result += std::format(
                    "{}: {}",
                    pair.first,
                    InputKey<typename T::mapped_type>::_valueToString(
                        pair.second
                    )
                );
                ++count;
            }
            result += "}";
            return result;
        }
        else if constexpr (std::same_as<T, SelectionTag>)
        {
            return mstd::join(value.indices, ", ");
        }
        else
        {
            return std::format("{}", value);
        }
    }
}   // namespace input

#endif   // INPUT__INPUT_FILE_PARSER__INPUT_PARAM_TPP
