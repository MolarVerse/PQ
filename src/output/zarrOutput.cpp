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
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "exceptions.hpp"
#include "frame.hpp"
#include "h5mdLayout.hpp"
#include "jsonObject.hpp"
#include "unit_types.hpp"
#include "version.hpp"
#include "zarrWriter.hpp"

namespace out
{
    /**
     * @brief create the store directory and its root group
     *
     * @details the chunks are zstd compressed if PQ was built with zstd
     *
     * @param filename directory of the store
     * @param overwrite whether an existing store may be replaced
     * @param timeStep for the time of each frame
     *
     * @throw InputFileException if filename exists and overwrite is false,
     * or if it is a directory without zarr.json
     */
    ZarrOutput::ZarrOutput(
        const std::string &filename,
        bool               overwrite,
        Time               timeStep
    )
        : _path(filename),
          _timeStep(timeStep),
          _codec(zarr::zstdAvailable() ? zarr::Codec::ZSTD : zarr::Codec::BYTES)
    {
        if (std::filesystem::exists(_path))
        {
            if (!overwrite)
            {
                throw exc::InputFileException(
                    "File already exists - filename = " + filename
                );
            }

            if (std::filesystem::is_directory(_path) &&
                !std::filesystem::exists(_path / "zarr.json"))
            {
                throw exc::InputFileException(
                    "Directory is not a Zarr store and is not replaced - "
                    "filename = " +
                    filename
                );
            }

            std::filesystem::remove_all(_path);
        }

        json::JsonObject author;
        author.addString(h5md::NAME_ATTRIBUTE, h5md::PROGRAM);

        json::JsonObject creator;
        creator.addString(h5md::NAME_ATTRIBUTE, h5md::PROGRAM);
        creator.addString(h5md::VERSION_ATTRIBUTE, CURRENT_VERSION.to_string());

        json::JsonObject h5mdAttributes;
        h5mdAttributes.addIntegers(
            h5md::VERSION_ATTRIBUTE,
            {h5md::VERSION_MAJOR, h5md::VERSION_MINOR}
        );
        h5mdAttributes.addObject(h5md::AUTHOR_GROUP, author);
        h5mdAttributes.addObject(h5md::CREATOR_GROUP, creator);

        json::JsonObject attributes;
        attributes.addObject(h5md::H5MD_GROUP, h5mdAttributes);

        zarr::writeGroup(_path, attributes);
    }

    ZarrOutput::~ZarrOutput() = default;

    /**
     * @brief append one frame
     *
     * @param frame
     * @param step
     *
     * @throw InputFileException if the number of atoms changed
     */
    void ZarrOutput::write(const Frame &frame, size_t step)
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

        const auto stepValue = static_cast<std::int64_t>(step);
        const auto time      = static_cast<double>(step) * _timeStep;

        _values.fill(frame);
        _box->append(stepValue, time, _values.boxEdges);
        _position->append(stepValue, time, _values.position);
        _velocity->append(stepValue, time, _values.velocity);
        _force->append(stepValue, time, _values.force);
        _charge->append(stepValue, time, _values.charge);
        _potentialEnergy->append(stepValue, time, _values.potentialEnergy);
    }

    /**
     * @brief write the frames of the last chunk
     */
    void ZarrOutput::close()
    {
        if (_nAtoms == 0)
        {
            return;
        }

        _box->flush();
        _position->flush();
        _velocity->flush();
        _force->flush();
        _charge->flush();
        _potentialEnergy->flush();
    }

    /**
     * @brief create the particle, observable and parameter groups from the
     * first frame
     *
     * @param frame
     */
    void ZarrOutput::_init(const Frame &frame)
    {
        _nAtoms = frame.atoms.size();

        const auto particles = _path / h5md::PARTICLES_GROUP;
        const auto all       = particles / h5md::ALL_GROUP;
        const auto box       = all / h5md::BOX_GROUP;
        zarr::writeGroup(particles, {});
        zarr::writeGroup(all, {});
        const auto species = h5md::species(frame);
        zarr::writeArray(
            all / h5md::SPECIES,
            std::span<const std::int32_t>{species},
            _codec
        );

        json::JsonObject boxAttributes;
        boxAttributes.addInteger(
            h5md::DIMENSION_ATTRIBUTE,
            h5md::BOX_DIMENSION
        );
        boxAttributes.addStrings(h5md::BOUNDARY_ATTRIBUTE, h5md::boundary());
        zarr::writeGroup(box, boxAttributes);

        _box = std::make_unique<zarr::Element<double>>(
            box,
            h5md::BOX_EDGES,
            std::vector<std::size_t>{3, 3},
            ZARR_CHUNK_FRAMES,
            _codec
        );
        _position = std::make_unique<zarr::Element<float>>(
            all,
            h5md::POSITION,
            std::vector<std::size_t>{_nAtoms, 3},
            ZARR_CHUNK_FRAMES,
            _codec
        );
        _velocity = std::make_unique<zarr::Element<float>>(
            all,
            h5md::VELOCITY,
            std::vector<std::size_t>{_nAtoms, 3},
            ZARR_CHUNK_FRAMES,
            _codec
        );
        _force = std::make_unique<zarr::Element<float>>(
            all,
            h5md::FORCE,
            std::vector<std::size_t>{_nAtoms, 3},
            ZARR_CHUNK_FRAMES,
            _codec
        );
        _charge = std::make_unique<zarr::Element<float>>(
            all,
            h5md::CHARGE,
            std::vector<std::size_t>{_nAtoms},
            ZARR_CHUNK_FRAMES,
            _codec
        );

        const auto observables = _path / h5md::OBSERVABLES_GROUP;
        zarr::writeGroup(observables, {});
        _potentialEnergy = std::make_unique<zarr::Element<double>>(
            observables,
            h5md::POTENTIAL_ENERGY,
            std::vector<std::size_t>{},
            ZARR_CHUNK_FRAMES,
            _codec
        );

        json::JsonObject parameters;
        parameters.addStrings(h5md::ATOM_NAMES, h5md::atomNames(frame));
        zarr::writeGroup(_path / h5md::PARAMETERS_GROUP, parameters);
    }

}   // namespace out
