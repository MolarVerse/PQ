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

#include "h5mdOutput.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "frame.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"

#ifdef WITH_HDF5
#include "h5mdLayout.hpp"
#include "hdf5Wrapper.hpp"
#endif

namespace out
{
    /**
     * @brief whether PQ was built with HDF5
     *
     * @return bool
     */
    bool H5mdOutput::available()
    {
#ifdef WITH_HDF5
        return true;
#else
        return false;
#endif
    }

}   // namespace out

#ifdef WITH_HDF5

namespace out
{
    /**
     * @brief HDF5 file, created with the first frame, and the H5MD elements
     * written each frame
     */
    struct H5mdOutput::Impl
    {
        std::string                 fileName;
        bool                        overwrite;
        std::optional<hdf5::Handle> file;
        std::size_t                 nAtoms = 0;
        std::vector<h5md::Element>  layout;
        std::vector<hdf5::Element>  elements;
        std::vector<double>         values;
        OutputUnits                 outputUnits;

        mstd::ConstRef<UnitSettings> unitSettings;

        Impl(
            std::string         fileName,
            bool                overwrite,
            const UnitSettings &unitSettings
        );

        void init(const Frame &frame);
        void write(const Frame &frame, std::size_t step, const Time &time);
    };

    /**
     * @brief keep what is needed to create the file with the first frame
     *
     * @param fileName_
     * @param overwrite_ whether an existing file may be replaced
     * @param unitSettings_ units of the written datasets, only referenced
     */
    H5mdOutput::Impl::Impl(
        std::string         fileName_,
        bool                overwrite_,
        const UnitSettings &unitSettings_
    )
        : fileName(std::move(fileName_)),
          overwrite(overwrite_),
          outputUnits(unitSettings_.getH5MDOutputUnits()),
          unitSettings(unitSettings_)
    {
    }

    /**
     * @brief create the file with the H5MD header and the groups, datasets
     * and elements of the first frame
     *
     * @param frame
     */
    void H5mdOutput::Impl::init(const Frame &frame)
    {
        nAtoms      = frame.atoms.size();
        outputUnits = unitSettings->getH5MDOutputUnits();

        file.emplace(
            H5Fcreate(
                fileName.c_str(),
                overwrite ? H5F_ACC_TRUNC : H5F_ACC_EXCL,
                H5P_DEFAULT,
                H5P_DEFAULT
            ),
            H5Fclose
        );

        for (const auto &group : h5md::fileGroups())
        {
            const auto handle =
                hdf5::createGroup(file->get(), std::string{group.path});
            hdf5::writeAttributes(handle.get(), group.attributes);
        }

        for (const auto &group : h5md::frameGroups(outputUnits))
        {
            const auto handle =
                hdf5::createGroup(file->get(), std::string{group.path});
            hdf5::writeAttributes(handle.get(), group.attributes);

            for (const auto &dataset : group.datasets)
            {
                hdf5::writeDataset(
                    file->get(),
                    h5md::path(group, dataset.name),
                    dataset.read(frame)
                );
            }

            for (const auto &element : group.elements)
            {
                const auto shape = h5md::frameShape(element, nAtoms);
                elements.emplace_back(
                    file->get(),
                    h5md::path(group, element.name),
                    h5md::elementSeries(element),
                    hdf5::fileType(element.precision),
                    hdf5::Shape{shape.begin(), shape.end()}
                );
                layout.push_back(element);
            }
        }
    }

    /**
     * @brief append one frame to every element and flush the file
     *
     * @param frame
     * @param step
     * @param time
     *
     * @throw InputFileException if the number of atoms changed
     */
    void H5mdOutput::Impl::write(
        const Frame &frame,
        size_t       step,
        const Time  &time
    )
    {
        if (nAtoms == 0)
        {
            init(frame);
        }

        if (frame.atoms.size() != nAtoms)
        {
            throw exc::InputFileException(
                "H5MD output needs the same number of atoms in every frame"
            );
        }

        for (auto &&[element, series] : std::views::zip(layout, elements))
        {
            element.fill(frame, outputUnits, values);
            series.append(
                static_cast<std::int64_t>(step),
                time.numerical_value_in(fs),
                values
            );
        }

        hdf5::check(H5Fflush(file->get(), H5F_SCOPE_LOCAL));
    }

    /**
     * @brief check that the H5MD file may be written; it is created with the
     * first frame, so a run without frames leaves no file
     *
     * @param fileName
     * @param overwrite whether an existing file may be replaced
     * @param unitSettings units of the written datasets, only referenced
     *
     * @throw InputFileException if the file exists and overwrite is false
     */
    H5mdOutput::H5mdOutput(
        const std::string  &fileName,
        bool                overwrite,
        const UnitSettings &unitSettings
    )
    {
        // TODO(97gamjak): https://github.com/MolarVerse/PQ/issues/1399
        // remove exception from constructor
        if (!overwrite && std::filesystem::exists(fileName))
        {
            throw exc::InputFileException(
                "File already exists - fileName = " + fileName
            );
        }

        _impl = std::make_unique<Impl>(fileName, overwrite, unitSettings);
    }

    /**
     * @brief append one frame
     *
     * @param frame
     * @param step
     */
    void H5mdOutput::write(const Frame &frame, size_t step, const Time &time)
    {
        _impl->write(frame, step, time);
    }

}   // namespace out

#else   // WITH_HDF5

namespace out
{
    struct H5mdOutput::Impl
    {
    };

    /**
     * @brief without HDF5 there is no file; TrajOutput
     * refuses traj_format = h5md before
     */
    H5mdOutput::H5mdOutput(
        const std::string & /*fileName*/,
        bool /*overwrite*/,
        const UnitSettings & /*unitSettings*/
    )
    {
    }

    /**
     * @brief without HDF5 there is no file to write to
     */
    void H5mdOutput::
        write(const Frame & /*frame*/, size_t /*step*/, const Time & /*time*/)
    {
    }

}   // namespace out

#endif   // WITH_HDF5

namespace out
{
    // after Impl is complete in both builds
    H5mdOutput::~H5mdOutput() = default;

    /**
     * @brief write everything and close the file
     */
    void H5mdOutput::close() { _impl.reset(); }

}   // namespace out
