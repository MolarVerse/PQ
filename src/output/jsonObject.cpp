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

#include <array>
#include <cmath>
#include <cstddef>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "textBuffer.hpp"

namespace out::json
{
    namespace
    {
        template <typename T>
        void putJoined(TextBuffer &buffer, std::span<const T> values);

        // one element of a list or object, by its C++ type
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
            else if constexpr (std::is_same_v<T, std::span<const double>>)
            {
                putList(buffer, value);
            }
            else if constexpr (std::is_same_v<T, JsonObject>)
            {
                buffer.append(value.str());
            }
            else
            {
                static_assert(std::is_same_v<T, Member>);
                buffer.put('"').append(value.key).append(R"(": )");
                buffer.append(value.value);
            }
        }

        // the values separated by ", "
        template <typename T>
        void putJoined(TextBuffer &buffer, std::span<const T> values)
        {
            if (values.empty())
            {
                return;
            }

            putElement(buffer, values.front());
            for (const auto &value : values | std::views::drop(1))
            {
                buffer.append(", ");
                putElement(buffer, value);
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
     * @brief "key": ["text", ...]
     *
     * @param key
     * @param texts
     */
    void JsonObject::addStrings(
        std::string_view                key,
        const std::vector<std::string> &texts
    )
    {
        TextBuffer value;
        putList(value, std::span<const std::string>{texts});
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
     * @brief "key": [value, ...]
     *
     * @param key
     * @param values
     */
    void JsonObject::addIntegers(
        std::string_view                key,
        const std::vector<std::size_t> &values
    )
    {
        TextBuffer value;
        putList(value, std::span<const std::size_t>{values});
        addValue(key, value);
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
     * @brief "key": [true, false, ...]
     *
     * @param key
     * @param values
     */
    void JsonObject::addBools(
        std::string_view      key,
        std::span<const bool> values
    )
    {
        TextBuffer value;
        putList(value, values);
        addValue(key, value);
    }

    /**
     * @brief "key": [[..], [..], [..]] of a 3x3 matrix in row order
     *
     * @param key
     * @param values
     */
    void JsonObject::addMatrix(
        std::string_view                     key,
        std::span<const double, MATRIX_SIZE> values
    )
    {
        const std::array<std::span<const double>, MATRIX_DIM> rows{
            values.subspan<0, MATRIX_DIM>(),
            values.subspan<MATRIX_DIM, MATRIX_DIM>(),
            values.subspan<2 * MATRIX_DIM, MATRIX_DIM>()
        };

        TextBuffer value;
        putList(value, std::span<const std::span<const double>>{rows});
        addValue(key, value);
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
     * @brief "key": [{...}, ...]
     *
     * @param key
     * @param objects
     */
    void JsonObject::addObjects(
        std::string_view               key,
        const std::vector<JsonObject> &objects
    )
    {
        TextBuffer value;
        putList(value, std::span<const JsonObject>{objects});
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
        _members.push_back(
            {.key = std::string{key}, .value = std::string{value.view()}}
        );
    }

    /**
     * @brief the object with all members in the order they were added
     *
     * @return std::string
     */
    std::string JsonObject::str() const
    {
        TextBuffer text;
        text.put('{');
        putJoined(text, std::span<const Member>{_members});
        text.put('}');
        return std::string{text.view()};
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
        putJoined(buffer, values);
        buffer.put(']');
    }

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
    template void putList<std::span<const double>>(
        TextBuffer &,
        std::span<const std::span<const double>>
    );
    template void putList<JsonObject>(
        TextBuffer &,
        std::span<const JsonObject>
    );

}   // namespace out::json
