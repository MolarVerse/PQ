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

#include "ulmWriter.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "jsonObject.hpp"
#include "textBuffer.hpp"

static_assert(
    std::endian::native == std::endian::little,
    "the ULM writer writes little endian data only"
);

namespace out::ulm
{
    /**
     * @brief write the header of a file without items
     *
     * @param stream an empty output stream that supports seeking
     */
    void Writer::writeHeader(std::ostream &stream)
    {
        stream.write(
            FILE_TAG.data(),
            static_cast<std::streamsize>(FILE_TAG.size())
        );
        _writeInt(stream, FORMAT_VERSION);
        _writeInt(stream, static_cast<std::int64_t>(_nItems));
        _writeInt(stream, _offsetsPosition);
        _writeRaw(stream, std::span<const std::int64_t>{_offsets});
    }

    /**
     * @brief write a float64 array at the next 8-byte boundary
     *
     * @param stream
     * @param values in C order
     * @param shape
     * @return Array
     */
    Array Writer::writeArray(
        std::ostream                   &stream,
        std::span<const double>         values,
        const std::vector<std::size_t> &shape
    )
    {
        const auto offset = _align(stream);
        _writeRaw(stream, values);

        return {.shape = shape, .dtype = "float64", .offset = offset};
    }

    /**
     * @brief write an int64 array at the next 8-byte boundary
     *
     * @param stream
     * @param values in C order
     * @param shape
     * @return Array
     */
    Array Writer::writeArray(
        std::ostream                   &stream,
        std::span<const std::int64_t>   values,
        const std::vector<std::size_t> &shape
    )
    {
        const auto offset = _align(stream);
        _writeRaw(stream, values);

        return {.shape = shape, .dtype = "int64", .offset = offset};
    }

    /**
     * @brief append the JSON of one item, register it and flush
     *
     * @details a full offsets table is copied to the end of the file with
     * OFFSETS_GROWTH_FACTOR times its size
     *
     * @param stream
     * @param json
     */
    void Writer::writeItem(std::ostream &stream, std::string_view json)
    {
        const auto jsonPosition = _getPosition(stream);
        _writeInt(stream, static_cast<std::int64_t>(json.size()));
        stream.write(json.data(), static_cast<std::streamsize>(json.size()));

        if (_nItems >= _offsets.size())
        {
            _offsets.resize(_offsets.size() * OFFSETS_GROWTH_FACTOR, 0);
            _offsetsPosition = _align(stream);
            _writeRaw(stream, std::span<const std::int64_t>{_offsets});
            _writeIntAt(stream, _offsetsPosition, OFFSETS_POINTER_POSITION);
        }

        const auto index  = static_cast<std::int64_t>(_nItems);
        _offsets[_nItems] = jsonPosition;
        _writeIntAt(
            stream,
            jsonPosition,
            _offsetsPosition +
                (index * static_cast<std::int64_t>(sizeof(index)))
        );

        ++_nItems;
        _writeIntAt(
            stream,
            static_cast<std::int64_t>(_nItems),
            ITEM_COUNT_POSITION
        );

        stream.flush();
        stream.seekp(0, std::ios::end);
    }

    /**
     * @brief number of items written
     *
     * @return std::size_t
     */
    std::size_t Writer::getNItems() const { return _nItems; }

    /**
     * @brief current write position
     *
     * @param stream
     * @return std::int64_t
     */
    std::int64_t Writer::_getPosition(std::ostream &stream)
    {
        return static_cast<std::int64_t>(stream.tellp());
    }

    /**
     * @brief pad with '#' to the next multiple of ALIGNMENT bytes
     *
     * @param stream
     * @return std::int64_t the aligned position
     */
    std::int64_t Writer::_align(std::ostream &stream)
    {
        const auto position = _getPosition(stream);
        const auto rest     = position % ALIGNMENT;

        if (rest == 0)
        {
            return position;
        }

        const std::string padding(
            static_cast<std::size_t>(ALIGNMENT - rest),
            '#'
        );
        stream.write(
            padding.data(),
            static_cast<std::streamsize>(padding.size())
        );

        return position + ALIGNMENT - rest;
    }

    /**
     * @brief write an int64 at the current position
     *
     * @param stream
     * @param value
     */
    void Writer::_writeInt(std::ostream &stream, std::int64_t value)
    {
        _writeRaw(stream, std::span<const std::int64_t>{&value, 1});
    }

    /**
     * @brief overwrite an int64 at position
     *
     * @param stream
     * @param value
     * @param position
     */
    void Writer::_writeIntAt(
        std::ostream &stream,
        std::int64_t  value,
        std::int64_t  position
    )
    {
        stream.seekp(position);
        _writeInt(stream, value);
    }

    /**
     * @brief write values as raw bytes
     *
     * @tparam T
     * @param stream
     * @param values
     */
    template <typename T>
    void Writer::_writeRaw(std::ostream &stream, std::span<const T> values)
    {
        _bytes.resize(values.size_bytes());
        std::memcpy(_bytes.data(), values.data(), values.size_bytes());
        stream.write(
            _bytes.data(),
            static_cast<std::streamsize>(_bytes.size())
        );
    }

    /**
     * @brief "key.": {"ndarray": [shape, dtype, offset]} of a stored array
     *
     * @param object
     * @param key
     * @param array
     */
    void addArray(
        json::JsonObject &object,
        std::string_view  key,
        const Array      &array
    )
    {
        TextBuffer reference;
        reference.put('[');
        json::putList(reference, std::span<const std::size_t>{array.shape});
        reference.append(", ");
        json::putString(reference, array.dtype);
        reference.append(", ");
        json::putInteger(reference, static_cast<std::size_t>(array.offset));
        reference.put(']');

        json::JsonObject ndarray;
        ndarray.addValue("ndarray", reference);
        addChild(object, key, ndarray);
    }

    /**
     * @brief "key.": {...} of a ULM child object
     *
     * @param object
     * @param key
     * @param child
     */
    void addChild(
        json::JsonObject       &object,
        std::string_view        key,
        const json::JsonObject &child
    )
    {
        object.addObject(std::string(key) + '.', child);
    }

    /**
     * @brief "key": [[..], [..], [..]] of a 3x3 matrix in row order
     *
     * @param object
     * @param key
     * @param values
     */
    void addMatrix(
        json::JsonObject                    &object,
        std::string_view                     key,
        std::span<const double, MATRIX_SIZE> values
    )
    {
        TextBuffer matrix;
        matrix.put('[');
        for (std::size_t row = 0; row < MATRIX_DIM; ++row)
        {
            if (row > 0)
            {
                matrix.append(", ");
            }

            json::putList(matrix, values.subspan(row * MATRIX_DIM, MATRIX_DIM));
        }
        matrix.put(']');

        object.addValue(key, matrix);
    }

}   // namespace out::ulm
