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

#include "jsonObject.hpp"

#include <cmath>
#include <cstddef>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include "textBuffer.hpp"

namespace out::json
{
    namespace
    {
        // one list element by its C++ type
        template <typename T>
        void putElement(TextBuffer &buffer, const T &value)
        {
            if constexpr (std::is_same_v<T, std::string>)
            {
                putString(buffer, value);
            }
            else if constexpr (std::is_same_v<T, std::size_t>)
            {
                putInteger(buffer, value);
            }
            else if constexpr (std::is_same_v<T, double>)
            {
                putNumber(buffer, value);
            }
            else if constexpr (std::is_same_v<T, bool>)
            {
                putBool(buffer, value);
            }
            else
            {
                static_assert(std::is_same_v<T, JsonObject>);
                buffer.append(value.str());
            }
        }
    }   // namespace

    /**
     * @brief "key": "text"
     *
     * @param key
     * @param text
     */
    void JsonObject::addString(std::string_view key, std::string_view text)
    {
        TextBuffer value;
        putString(value, text);
        addValue(key, value);
    }

    /**
     * @brief "key": value
     *
     * @param key
     * @param value
     */
    void JsonObject::addInteger(std::string_view key, std::size_t value)
    {
        TextBuffer text;
        putInteger(text, value);
        addValue(key, text);
    }

    /**
     * @brief "key": value, read back as the same double
     *
     * @param key
     * @param value
     */
    void JsonObject::addNumber(std::string_view key, double value)
    {
        TextBuffer text;
        putNumber(text, value);
        addValue(key, text);
    }

    /**
     * @brief "key": true or false
     *
     * @param key
     * @param value
     */
    void JsonObject::addBool(std::string_view key, bool value)
    {
        TextBuffer text;
        putBool(text, value);
        addValue(key, text);
    }

    /**
     * @brief "key": {...}
     *
     * @param key
     * @param object
     */
    void JsonObject::addObject(std::string_view key, const JsonObject &object)
    {
        TextBuffer value;
        value.append(object.str());
        addValue(key, value);
    }

    /**
     * @brief "key": value of a value written with the put functions
     *
     * @param key
     * @param value
     */
    void JsonObject::addValue(std::string_view key, const TextBuffer &value)
    {
        TextBuffer member;
        putString(member, key);
        member.append(": ").append(value.view());
        _members.emplace_back(member.view());
    }

    /**
     * @brief "key": [a, b, ...]
     *
     * @param key
     * @param values
     */
    template <typename T>
    void JsonObject::addList(std::string_view key, std::span<const T> values)
    {
        TextBuffer value;
        putList(value, values);
        addValue(key, value);
    }

    /**
     * @brief the object with all members in the order they were added
     *
     * @return std::string
     */
    std::string JsonObject::str() const
    {
        std::string text{"{"};

        if (!_members.empty())
        {
            text += _members.front();
        }

        for (const auto &member : _members | std::views::drop(1))
        {
            text += ", ";
            text += member;
        }

        text += '}';
        return text;
    }

    /**
     * @brief text in quotes with quotes and backslashes escaped
     *
     * @param buffer
     * @param text
     */
    void putString(TextBuffer &buffer, std::string_view text)
    {
        buffer.put('"');
        for (const auto character : text)
        {
            if (character == '"' || character == '\\')
            {
                buffer.put('\\');
            }

            buffer.put(character);
        }
        buffer.put('"');
    }

    /**
     * @brief an unsigned integer
     *
     * @param buffer
     * @param value
     */
    void putInteger(TextBuffer &buffer, std::size_t value)
    {
        buffer.left(value, 0);
    }

    /**
     * @brief a double as Python's json module reads it, also NaN and inf
     *
     * @param buffer
     * @param value
     */
    void putNumber(TextBuffer &buffer, double value)
    {
        if (std::isnan(value))
        {
            buffer.append("NaN");
        }
        else if (std::isinf(value))
        {
            buffer.append(value > 0.0 ? "Infinity" : "-Infinity");
        }
        else
        {
            buffer.exactScientific(value, 0);
        }
    }

    /**
     * @brief true or false
     *
     * @param buffer
     * @param value
     */
    void putBool(TextBuffer &buffer, bool value)
    {
        buffer.append(value ? "true" : "false");
    }

    /**
     * @brief [a, b, ...] of the values
     *
     * @param buffer
     * @param values
     */
    template <typename T>
    void putList(TextBuffer &buffer, std::span<const T> values)
    {
        buffer.put('[');

        if (!values.empty())
        {
            putElement(buffer, values.front());
        }

        for (const auto &value : values | std::views::drop(1))
        {
            buffer.append(", ");
            putElement(buffer, value);
        }

        buffer.put(']');
    }

    template void JsonObject::addList<std::string>(
        std::string_view,
        std::span<const std::string>
    );
    template void JsonObject::addList<std::size_t>(
        std::string_view,
        std::span<const std::size_t>
    );
    template void JsonObject::addList<double>(
        std::string_view,
        std::span<const double>
    );
    template void JsonObject::addList<bool>(
        std::string_view,
        std::span<const bool>
    );
    template void JsonObject::addList<JsonObject>(
        std::string_view,
        std::span<const JsonObject>
    );

    template void putList<std::string>(
        TextBuffer &,
        std::span<const std::string>
    );
    template void putList<std::size_t>(
        TextBuffer &,
        std::span<const std::size_t>
    );
    template void putList<double>(TextBuffer &, std::span<const double>);
    template void putList<bool>(TextBuffer &, std::span<const bool>);
    template void putList<JsonObject>(
        TextBuffer &,
        std::span<const JsonObject>
    );

}   // namespace out::json
