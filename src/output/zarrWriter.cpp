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

#include "zarrWriter.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "exceptions.hpp"
#include "h5mdLayout.hpp"
#include "jsonObject.hpp"

#ifdef WITH_ZSTD
#include <zstd.h>
#endif

// the bytes codec says little endian and chunks are copied from memory
static_assert(std::endian::native == std::endian::little);

namespace out::zarr
{
    /**
     * @brief whether PQ was built with zstd
     *
     * @return bool
     */
    bool zstdAvailable()
    {
#ifdef WITH_ZSTD
        return true;
#else
        return false;
#endif
    }

    /**
     * @brief JSON attributes of a Zarr group or array
     *
     * @param attributes
     *
     * @return json::JsonObject
     */
    json::JsonObject jsonAttributes(
        const std::vector<h5md::Attribute> &attributes
    )
    {
        json::JsonObject object;
        for (const auto &attribute : attributes)
        {
            if (const auto *integers =
                    std::get_if<std::vector<int>>(&attribute.value))
            {
                std::vector<std::size_t> numbers;
                numbers.reserve(integers->size());
                for (const auto integer : *integers)
                {
                    numbers.push_back(static_cast<std::size_t>(integer));
                }
                object.addList<std::size_t>(attribute.name, numbers);
            }
            else if (const auto *text =
                         std::get_if<std::string>(&attribute.value))
            {
                object.addString(attribute.name, *text);
            }
            else
            {
                object.addList<std::string>(
                    attribute.name,
                    std::get<std::vector<std::string>>(attribute.value)
                );
            }
        }

        return object;
    }

    /**
     * @brief replace the file at path by content
     *
     * @details written next to it and renamed, so a reader or a crash never
     * sees half a file
     *
     * @param path
     * @param content
     */
    void writeFile(const std::filesystem::path &path, std::string_view content)
    {
        auto partial  = path;
        partial      += ".partial";

        {
            std::ofstream file{partial, std::ios::binary | std::ios::trunc};
            if (!file.is_open())
            {
                throw exc::InputFileException(
                    "Could not write Zarr file - fileName = " + path.string()
                );
            }

            file.write(
                content.data(),
                static_cast<std::streamsize>(content.size())
            );
        }

        std::filesystem::rename(partial, path);
    }

    /**
     * @brief create the group directory and its zarr.json
     *
     * @param path
     * @param attributes
     */
    void writeGroup(
        const std::filesystem::path &path,
        const json::JsonObject      &attributes
    )
    {
        json::JsonObject metadata;
        metadata.addInteger("zarr_format", 3);
        metadata.addString("node_type", "group");
        metadata.addObject("attributes", attributes);

        std::filesystem::create_directories(path);
        writeFile(path / "zarr.json", metadata.str());
    }

    /**
     * @brief the codecs entry of zarr.json
     *
     * @param codec
     *
     * @return std::vector<json::JsonObject>
     *
     * @throw CompileTimeException for zstd if PQ was built without it
     */
    std::vector<json::JsonObject> codecs(Codec codec)
    {
        json::JsonObject endian;
        endian.addString("endian", "little");

        json::JsonObject bytes;
        bytes.addString("name", "bytes");
        bytes.addObject("configuration", endian);

        if (codec == Codec::BYTES)
        {
            return {bytes};
        }

#ifdef WITH_ZSTD
        json::JsonObject level;
        level.addInteger(
            "level",
            static_cast<std::size_t>(ZSTD_CLEVEL_DEFAULT)
        );
        level.addBool("checksum", false);

        json::JsonObject zstd;
        zstd.addString("name", "zstd");
        zstd.addObject("configuration", level);

        return {bytes, zstd};
#else
        throw exc::CompileTimeException(
            "Zarr zstd codec needs PQ built with -DBUILD_WITH_ZSTD=ON"
        );
#endif
    }

    /**
     * @brief chunk file content of the raw little endian bytes
     *
     * @param bytes
     * @param codec
     *
     * @return std::string
     *
     * @throw CompileTimeException for zstd if PQ was built without it
     */
    std::string encode(std::string_view bytes, Codec codec)
    {
        if (codec == Codec::BYTES)
        {
            return std::string{bytes};
        }

#ifdef WITH_ZSTD
        std::string compressed(ZSTD_compressBound(bytes.size()), '\0');

        const auto size = ZSTD_compress(
            compressed.data(),
            compressed.size(),
            bytes.data(),
            bytes.size(),
            ZSTD_CLEVEL_DEFAULT
        );
        compressed.resize(size);
        return compressed;
#else
        throw exc::CompileTimeException(
            "Zarr zstd codec needs PQ built with -DBUILD_WITH_ZSTD=ON"
        );
#endif
    }

    template <>
    std::string_view dataType<std::int32_t>()
    {
        return "int32";
    }

    template <>
    std::string_view dataType<std::int64_t>()
    {
        return "int64";
    }

    template <>
    std::string_view dataType<float>()
    {
        return "float32";
    }

    template <>
    std::string_view dataType<double>()
    {
        return "float64";
    }

    /**
     * @brief zarr.json of a regular chunked array with fill value 0
     *
     * @param shape
     * @param chunkShape
     * @param codec
     * @param attributes
     *
     * @return json::JsonObject
     */
    template <typename T>
    json::JsonObject arrayMetadata(
        const std::vector<std::size_t> &shape,
        const std::vector<std::size_t> &chunkShape,
        Codec                           codec,
        const json::JsonObject         &attributes
    )
    {
        json::JsonObject chunkConfiguration;
        chunkConfiguration.addList<std::size_t>("chunk_shape", chunkShape);

        json::JsonObject chunkGrid;
        chunkGrid.addString("name", "regular");
        chunkGrid.addObject("configuration", chunkConfiguration);

        json::JsonObject separator;
        separator.addString("separator", "/");

        json::JsonObject chunkKeyEncoding;
        chunkKeyEncoding.addString("name", "default");
        chunkKeyEncoding.addObject("configuration", separator);

        json::JsonObject metadata;
        metadata.addInteger("zarr_format", 3);
        metadata.addString("node_type", "array");
        metadata.addList<std::size_t>("shape", shape);
        metadata.addString("data_type", dataType<T>());
        metadata.addObject("chunk_grid", chunkGrid);
        metadata.addObject("chunk_key_encoding", chunkKeyEncoding);
        metadata.addInteger("fill_value", 0);
        metadata.addList<json::JsonObject>("codecs", codecs(codec));
        metadata.addObject("attributes", attributes);

        return metadata;
    }

    /**
     * @brief write a 1-D array of fixed size in one chunk
     *
     * @param path
     * @param values
     * @param codec
     */
    template <typename T>
    void writeArray(
        const std::filesystem::path &path,
        std::span<const T>           values,
        Codec                        codec
    )
    {
        const std::vector<std::size_t> shape{values.size()};
        const auto metadata = arrayMetadata<T>(shape, shape, codec, {});

        std::string bytes(values.size_bytes(), '\0');
        std::memcpy(bytes.data(), values.data(), values.size_bytes());

        std::filesystem::create_directories(path / "c");
        writeFile(path / "c" / "0", encode(bytes, codec));
        writeFile(path / "zarr.json", metadata.str());
    }

    /**
     * @brief create the array directory with zarr.json of zero frames
     *
     * @param path
     * @param frameShape shape of one frame, empty for a scalar
     * @param chunkFrames frames per chunk
     * @param codec
     * @param attributes
     *
     * @throw CompileTimeException for zstd if PQ was built without it
     */
    template <typename T>
    Array<T>::Array(
        std::filesystem::path           path,
        const std::vector<std::size_t> &frameShape,
        std::size_t                     chunkFrames,
        Codec                           codec,
        json::JsonObject                attributes
    )
        : _path(std::move(path)),
          _frameShape(frameShape),
          _frameSize(
              std::accumulate(
                  frameShape.begin(),
                  frameShape.end(),
                  std::size_t{1},
                  std::multiplies{}
              )
          ),
          _chunkFrames(chunkFrames),
          _codec(codec),
          _attributes(std::move(attributes))
    {
        _chunk.reserve(_chunkFrames * _frameSize);

        std::filesystem::create_directories(_path);
        _writeMetadata();
    }

    /**
     * @brief append one frame; a full chunk is written to disk
     *
     * @param frame values of one frame in row-major order
     */
    template <typename T>
    void Array<T>::append(std::span<const T> frame)
    {
        _chunk.insert(_chunk.end(), frame.begin(), frame.end());
        ++_nFrames;

        if (_chunk.size() == _chunkFrames * _frameSize)
        {
            _writeChunk();
            _writeMetadata();
            _chunk.clear();
        }
    }

    /**
     * @brief write the frames of the chunk that is not full yet
     *
     * @details does nothing if no frame was appended since the last flush
     */
    template <typename T>
    void Array<T>::flush()
    {
        if (_chunk.empty() || _nFlushedFrames == _nFrames)
        {
            return;
        }

        _writeChunk();
        _writeMetadata();
        _nFlushedFrames = _nFrames;
    }

    /**
     * @brief number of appended frames
     *
     * @return std::size_t
     */
    template <typename T>
    std::size_t Array<T>::getNumberOfFrames() const
    {
        return _nFrames;
    }

    /**
     * @brief write the current chunk, padded with zeros to the full chunk
     */
    template <typename T>
    void Array<T>::_writeChunk()
    {
        const auto chunkIndex = (_nFrames - 1) / _chunkFrames;

        std::string bytes(_chunkFrames * _frameSize * sizeof(T), '\0');
        std::memcpy(bytes.data(), _chunk.data(), _chunk.size() * sizeof(T));

        auto chunkPath = _path / "c" / std::to_string(chunkIndex);
        for (std::size_t dim = 0; dim < _frameShape.size(); ++dim)
        {
            chunkPath /= "0";
        }

        std::filesystem::create_directories(chunkPath.parent_path());
        writeFile(chunkPath, encode(bytes, _codec));
    }

    /**
     * @brief write zarr.json with the number of frames as first dimension
     */
    template <typename T>
    void Array<T>::_writeMetadata() const
    {
        std::vector<std::size_t> shape{_nFrames};
        shape.insert(shape.end(), _frameShape.begin(), _frameShape.end());

        std::vector<std::size_t> chunkShape{_chunkFrames};
        chunkShape
            .insert(chunkShape.end(), _frameShape.begin(), _frameShape.end());

        const auto metadata =
            arrayMetadata<T>(shape, chunkShape, _codec, _attributes);
        writeFile(_path / "zarr.json", metadata.str());
    }

    /**
     * @brief value array of an element in the file precision
     *
     * @param path
     * @param precision
     * @param frameShape shape of one value, empty for a scalar
     * @param chunkFrames frames per chunk
     * @param codec
     * @param attributes
     *
     * @return std::variant<Array<float>, Array<double>>
     */
    std::variant<Array<float>, Array<double>> valueArray(
        const std::filesystem::path    &path,
        h5md::Precision                 precision,
        const std::vector<std::size_t> &frameShape,
        std::size_t                     chunkFrames,
        Codec                           codec,
        const json::JsonObject         &attributes
    )
    {
        if (precision == h5md::Precision::FLOAT32)
        {
            return Array<float>{
                path,
                frameShape,
                chunkFrames,
                codec,
                attributes
            };
        }

        return Array<double>{path, frameShape, chunkFrames, codec, attributes};
    }

    /**
     * @brief create the element group with its step, time and value arrays
     *
     * @param path group of the element
     * @param series names and attributes of the arrays
     * @param precision of the values in the file
     * @param frameShape shape of one value, empty for a scalar
     * @param chunkFrames frames per chunk
     * @param codec
     */
    Element::Element(
        const std::filesystem::path    &path,
        const h5md::ElementSeries      &series,
        h5md::Precision                 precision,
        const std::vector<std::size_t> &frameShape,
        std::size_t                     chunkFrames,
        Codec                           codec
    )
        : _step(
              path / series.step.name,
              {},
              chunkFrames,
              codec,
              jsonAttributes(series.step.attributes)
          ),
          _time(
              path / series.time.name,
              {},
              chunkFrames,
              codec,
              jsonAttributes(series.time.attributes)
          ),
          _value(valueArray(
              path / series.value.name,
              precision,
              frameShape,
              chunkFrames,
              codec,
              jsonAttributes(series.value.attributes)
          ))
    {
        writeGroup(path, {});
    }

    /**
     * @brief append the value of one step
     *
     * @param step
     * @param time in fs
     * @param value
     */
    void Element::append(
        std::int64_t            step,
        double                  time,
        std::span<const double> value
    )
    {
        _step.append(std::span{&step, 1});
        _time.append(std::span{&time, 1});

        if (auto *single = std::get_if<Array<float>>(&_value))
        {
            _singleValues.clear();
            for (const auto number : value)
            {
                _singleValues.push_back(static_cast<float>(number));
            }
            single->append(_singleValues);
        }
        else
        {
            std::get<Array<double>>(_value).append(value);
        }
    }

    /**
     * @brief write the frames of the chunks that are not full yet
     */
    void Element::flush()
    {
        _step.flush();
        _time.flush();

        if (auto *single = std::get_if<Array<float>>(&_value))
        {
            single->flush();
        }
        else
        {
            std::get<Array<double>>(_value).flush();
        }
    }

    template json::JsonObject arrayMetadata<std::int32_t>(
        const std::vector<std::size_t> &,
        const std::vector<std::size_t> &,
        Codec,
        const json::JsonObject &
    );

    template json::JsonObject arrayMetadata<double>(
        const std::vector<std::size_t> &,
        const std::vector<std::size_t> &,
        Codec,
        const json::JsonObject &
    );

    template void writeArray<std::int32_t>(
        const std::filesystem::path &,
        std::span<const std::int32_t>,
        Codec
    );

    template class Array<std::int64_t>;
    template class Array<float>;
    template class Array<double>;

}   // namespace out::zarr
