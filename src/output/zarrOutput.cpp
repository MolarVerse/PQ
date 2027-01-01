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

#include "zarrOutput.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <ranges>
#include <span>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "exceptions.hpp"
#include "frame.hpp"
#include "h5mdLayout.hpp"
#include "unitSettings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "zarrWriter.hpp"

namespace out
{
    /**
     * @brief check that the store may be written; the store is created with
     * the first frame, so a run without frames leaves no directory
     *
     * @details the chunks are zstd compressed if PQ was built with zstd
     *
     * @param fileName directory of the store
     * @param overwrite whether an existing store may be replaced
     * @param unitSettings units of the written arrays, only referenced
     *
     * @throw InputFileException if fileName exists and overwrite is false,
     * or if it is a directory without zarr.json
     */
    ZarrOutput::ZarrOutput(
        const std::string  &fileName,
        bool                overwrite,
        const UnitSettings &unitSettings
    )
        : _path(fileName),
          _codec(
              zarr::zstdAvailable() ? zarr::Codec::ZSTD : zarr::Codec::BYTES
          ),
          _overwrite(overwrite),
          _outputUnits(unitSettings.getH5MDOutputUnits()),
          _unitSettings(unitSettings)
    {
        _checkTarget();
    }

    /**
     * @brief check that the target may be replaced by a new store
     *
     * @throw InputFileException if the target exists and overwrite is false,
     * or if it is a directory without zarr.json
     */
    void ZarrOutput::_checkTarget() const
    {
        const auto fileName = _path.string();

        if (std::filesystem::exists(_path))
        {
            if (!_overwrite)
            {
                throw exc::InputFileException(
                    "File already exists - fileName = " + fileName
                );
            }

            if (std::filesystem::is_directory(_path) &&
                !std::filesystem::exists(_path / "zarr.json"))
            {
                throw exc::InputFileException(
                    "Directory is not a Zarr store and is not replaced - "
                    "fileName = " +
                    fileName
                );
            }
        }
    }

    ZarrOutput::~ZarrOutput() = default;

    /**
     * @brief append one frame
     *
     * @param frame
     * @param step
     * @param time
     *
     * @throw InputFileException if the number of atoms changed, or if at the
     * first frame the target may not be replaced
     */
    void ZarrOutput::write(const Frame &frame, size_t step, const Time &time)
    {
        if (_nAtoms == 0)
        {
            _init(frame);
        }

        if (frame.atoms.size() != _nAtoms)
        {
            throw exc::InputFileException(
                "Zarr output needs the same number of atoms in every frame"
            );
        }

        for (auto &&[element, array] : std::views::zip(_layout, _elements))
        {
            element.fill(frame, _outputUnits, _values);
            array.append(
                static_cast<std::int64_t>(step),
                time.numerical_value_in(fs),
                _values
            );
        }
    }

    /**
     * @brief write the frames of the last chunk
     */
    void ZarrOutput::close()
    {
        for (auto &element : _elements)
        {
            element.flush();
        }
    }

    /**
     * @brief replace an old store by the root group, the H5MD header and the
     * groups, arrays and elements of the first frame
     *
     * @details datasets of names are attributes of their group, numbers
     * are arrays
     *
     * @param frame
     */
    void ZarrOutput::_init(const Frame &frame)
    {
        _nAtoms      = frame.atoms.size();
        _outputUnits = _unitSettings->getH5MDOutputUnits();

        if (_overwrite)
        {
            _checkTarget();
            std::filesystem::remove_all(_path);
        }

        if (_path.has_parent_path())
            std::filesystem::create_directories(_path.parent_path());

        std::error_code error;
        if (!std::filesystem::create_directory(_path, error))
        {
            throw exc::InputFileException(
                "File already exists - fileName = " + _path.string()
            );
        }

        zarr::writeGroup(_path, {});
        for (const auto &group : h5md::fileGroups())
        {
            zarr::writeGroup(
                _path / group.path,
                zarr::jsonAttributes(group.attributes)
            );
        }

        for (const auto &group : h5md::frameGroups(_outputUnits))
        {
            const auto path       = _path / group.path;
            auto       attributes = zarr::jsonAttributes(group.attributes);

            for (const auto &dataset : group.datasets)
            {
                const auto values = dataset.read(frame);
                if (const auto *numbers =
                        std::get_if<std::vector<int>>(&values))
                {
                    zarr::writeArray(
                        path / dataset.name,
                        std::span<const std::int32_t>{*numbers},
                        _codec
                    );
                }
                else
                {
                    attributes.addList<std::string>(
                        dataset.name,
                        std::get<std::vector<std::string>>(values)
                    );
                }
            }
            zarr::writeGroup(path, attributes);

            for (const auto &element : group.elements)
            {
                _elements.emplace_back(
                    path / element.name,
                    h5md::elementSeries(element),
                    element.precision,
                    h5md::frameShape(element, _nAtoms),
                    ZARR_CHUNK_FRAMES,
                    _codec
                );
                _layout.push_back(element);
            }
        }
    }

}   // namespace out
