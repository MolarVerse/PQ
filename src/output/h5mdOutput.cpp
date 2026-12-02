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
#include <span>
#include <string>
#include <vector>

#include "atomicNumber.hpp"
#include "box.hpp"
#include "enums/units.hpp"
#include "exceptions.hpp"
#include "frame.hpp"
#include "staticMatrix.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"
#include "version.hpp"

#ifdef WITH_HDF5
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
     * @brief open HDF5 file and the H5MD elements written each frame
     */
    struct H5mdOutput::Impl
    {
        hdf5::Handle file;
        std::size_t  nAtoms = 0;

        std::unique_ptr<hdf5::Element<double>> box;
        std::unique_ptr<hdf5::Element<float>>  position;
        std::unique_ptr<hdf5::Element<float>>  velocity;
        std::unique_ptr<hdf5::Element<float>>  force;
        std::unique_ptr<hdf5::Element<float>>  charge;
        std::unique_ptr<hdf5::Element<double>> potentialEnergy;

        std::vector<float> buffer;

        mstd::ConstRef<UnitSettings> unitSettings;

        Impl(
            const std::string  &filename,
            bool                overwrite,
            const UnitSettings &unitSettings
        );

        void init(const Frame &frame);
        void write(const Frame &frame, std::size_t step, const Time &time);

        template <typename Get>
        void appendVectors(
            hdf5::Element<float> &element,
            std::int64_t          step,
            double                time,
            Get                   get
        );
    };

    /**
     * @brief create the file and write the H5MD header
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     * @param timeStepInFs
     */
    H5mdOutput::Impl::Impl(
        const std::string  &filename,
        bool                overwrite,
        const UnitSettings &unitSettings_
    )
        : file(
              H5Fcreate(
                  filename.c_str(),
                  overwrite ? H5F_ACC_TRUNC : H5F_ACC_EXCL,
                  H5P_DEFAULT,
                  H5P_DEFAULT
              ),
              H5Fclose
          ),
          unitSettings(unitSettings_)
    {
        const auto h5md = hdf5::createGroup(file.get(), "h5md");
        hdf5::writeAttribute(h5md.get(), "version", std::vector<int>{1, 1});

        const auto author = hdf5::createGroup(h5md.get(), "author");
        hdf5::writeAttribute(author.get(), "name", std::string{"PQ"});

        const auto creator = hdf5::createGroup(h5md.get(), "creator");
        hdf5::writeAttribute(creator.get(), "name", std::string{"PQ"});
        hdf5::writeAttribute(
            creator.get(),
            "version",
            CURRENT_VERSION.to_string()
        );
    }

    /**
     * @brief create the particle, observable and parameter groups from the
     * first frame
     *
     * @param frame
     */
    void H5mdOutput::Impl::init(const Frame &frame)
    {
        nAtoms = frame.atoms.size();

        std::vector<int>         speciesOfAtoms;
        std::vector<std::string> names;
        for (const auto &atom : frame.atoms)
        {
            speciesOfAtoms.push_back(atomicNumber(atom.name));
            names.push_back(atom.name);
        }

        const auto particles = hdf5::createGroup(file.get(), "particles");
        const auto all       = hdf5::createGroup(particles.get(), "all");
        hdf5::writeDataset(all.get(), "species", speciesOfAtoms);

        const auto boxGroup = hdf5::createGroup(all.get(), "box");
        hdf5::writeAttribute(boxGroup.get(), "dimension", std::vector<int>{3});
        hdf5::writeAttribute(
            boxGroup.get(),
            "boundary",
            std::vector<std::string>{"periodic", "periodic", "periodic"}
        );

        const auto nAtomsShape = static_cast<hsize_t>(nAtoms);

        const auto units = unitSettings->getH5MDOutputUnits();

        box = std::make_unique<hdf5::Element<double>>(
            boxGroup.get(),
            "edges",
            H5T_IEEE_F64LE,
            hdf5::Shape{3, 3},
            unitLabel(units.box, UnitLabelStyle::H5MD)
        );
        position = std::make_unique<hdf5::Element<float>>(
            all.get(),
            "position",
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3},
            unitLabel(units.position, UnitLabelStyle::H5MD)
        );
        velocity = std::make_unique<hdf5::Element<float>>(
            all.get(),
            "velocity",
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3},
            unitLabel(units.velocity, UnitLabelStyle::H5MD)
        );
        force = std::make_unique<hdf5::Element<float>>(
            all.get(),
            "force",
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3},
            unitLabel(units.force, UnitLabelStyle::H5MD)
        );
        charge = std::make_unique<hdf5::Element<float>>(
            all.get(),
            "charge",
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape},
            "e"
        );

        const auto observables = hdf5::createGroup(file.get(), "observables");
        potentialEnergy        = std::make_unique<hdf5::Element<double>>(
            observables.get(),
            "potential_energy",
            H5T_IEEE_F64LE,
            hdf5::Shape{},
            "kcal mol-1"
        );

        const auto parameters = hdf5::createGroup(file.get(), "parameters");
        hdf5::writeDataset(parameters.get(), "atom_names", names);

        buffer.resize(3 * nAtoms);
    }

    /**
     * @brief append a 3-vector per atom as float
     *
     * @param element
     * @param step
     * @param time in fs
     * @param get vector of atom i
     */
    template <typename Get>
    void H5mdOutput::Impl::appendVectors(
        hdf5::Element<float> &element,
        std::int64_t          step,
        double                time,
        Get                   get
    )
    {
        for (std::size_t atomIndex = 0; atomIndex < nAtoms; ++atomIndex)
        {
            const auto value = get(atomIndex);
            for (std::size_t dim = 0; dim < 3; ++dim)
            {
                buffer[(3 * atomIndex) + dim] = static_cast<float>(value[dim]);
            }
        }

        element.append(step, time, std::span<const float>{buffer});
    }

    /**
     * @brief append one frame to every element and flush the file
     *
     * @param frame
     * @param step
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

        const auto stepValue = static_cast<std::int64_t>(step);

        // H5MD edges are the box vectors as rows
        const auto edges = toUnit(
                               linalg::transpose(frame.box->getBoxMatrix()),
                               unitSettings->getH5MDOutputUnits().box
        )
                               .toStdVector();

        box->append(
            stepValue,
            time.numerical_value_in(fs),
            std::span<const double>{edges}
        );

        const auto &atoms = frame.atoms;
        appendVectors(
            *position,
            stepValue,
            time.numerical_value_in(fs),
            [&](std::size_t atomIndex)
            {
                return toUnit(
                    frame.box->wrapPositionIntoBox(atoms[atomIndex].position),
                    unitSettings->getH5MDOutputUnits().position
                );
            }
        );
        appendVectors(
            *velocity,
            stepValue,
            time.numerical_value_in(fs),
            [&](std::size_t atomIndex)
            {
                return toUnit(
                    atoms[atomIndex].velocity,
                    unitSettings->getH5MDOutputUnits().velocity
                );
            }
        );
        appendVectors(
            *force,
            stepValue,
            time.numerical_value_in(fs),
            [&](std::size_t atomIndex)
            {
                return toUnit(
                    atoms[atomIndex].force,
                    unitSettings->getH5MDOutputUnits().force
                );
            }
        );

        for (std::size_t atomIndex = 0; atomIndex < nAtoms; ++atomIndex)
        {
            buffer[atomIndex] = static_cast<float>(
                atoms[atomIndex].charge.numerical_value_in(elementary_charge)
            );
        }
        charge->append(
            stepValue,
            time.numerical_value_in(fs),
            std::span<const float>{buffer.data(), nAtoms}
        );

        const auto energy =
            frame.potentialEnergy.numerical_value_in(kcal_per_mol);
        potentialEnergy->append(
            stepValue,
            time.numerical_value_in(fs),
            std::span<const double>{&energy, 1}
        );

        hdf5::check(H5Fflush(file.get(), H5F_SCOPE_LOCAL));
    }

    /**
     * @brief create the H5MD file
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     * @param timeStep in fs, for the time of each frame
     *
     * @throw InputFileException if the file exists and overwrite is false
     */
    H5mdOutput::H5mdOutput(
        const std::string  &filename,
        bool                overwrite,
        const UnitSettings &unitSettings
    )
    {
        // TODO(97gamjak): https://github.com/MolarVerse/PQ/issues/1399
        // remove exception from constructor
        if (!overwrite && std::filesystem::exists(filename))
        {
            throw exc::InputFileException(
                "File already exists - filename = " + filename
            );
        }

        _impl = std::make_unique<Impl>(filename, overwrite, unitSettings);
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
        const std::string & /*filename*/,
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
