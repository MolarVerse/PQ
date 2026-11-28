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

#ifndef OUTPUT__JSON_OBJECT_HPP
#define OUTPUT__JSON_OBJECT_HPP

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "textBuffer.hpp"

/**
 * @brief JSON text written like Python's json.dumps, for the metadata of the
 * ASE trajectory and the Zarr output
 */
namespace out::json
{
    inline constexpr std::size_t MATRIX_DIM  = 3;
    inline constexpr std::size_t MATRIX_SIZE = MATRIX_DIM * MATRIX_DIM;

    /**
     * @brief one "key": value of an object, value already JSON text
     */
    struct Member
    {
        std::string key;
        std::string value;
    };

    /**
     * @brief JSON object with its members in the order they were added
     */
    class JsonObject
    {
       private:
        std::vector<Member> _members;

       public:
        void addString(std::string_view key, std::string_view text);
        void addStrings(
            std::string_view                key,
            const std::vector<std::string> &texts
        );
        void addInteger(std::string_view key, std::size_t value);
        void addIntegers(
            std::string_view                key,
            const std::vector<std::size_t> &values
        );
        void addNumber(std::string_view key, double value);
        void addBool(std::string_view key, bool value);
        void addBools(std::string_view key, std::span<const bool> values);
        void addMatrix(
            std::string_view                     key,
            std::span<const double, MATRIX_SIZE> values
        );
        void addObject(std::string_view key, const JsonObject &object);
        void addObjects(
            std::string_view               key,
            const std::vector<JsonObject> &objects
        );
        void addValue(std::string_view key, const TextBuffer &value);

        [[nodiscard]] std::string str() const;
    };

    void putString(TextBuffer &buffer, std::string_view text);
    void putInteger(TextBuffer &buffer, std::size_t value);
    void putNumber(TextBuffer &buffer, double value);
    void putBool(TextBuffer &buffer, bool value);

    template <typename T>
    void putList(TextBuffer &buffer, std::span<const T> values);

}   // namespace out::json

#endif   // OUTPUT__JSON_OBJECT_HPP
