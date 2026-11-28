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
#include <string>
#include <vector>

#include "exceptions.hpp"
#include "frame.hpp"
#include "version.hpp"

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
     * @brief open HDF5 file and the H5MD elements written each frame
     */
    struct H5mdOutput::Impl
    {
        hdf5::Handle file;
        double       timeStep;
        std::size_t  nAtoms = 0;

        std::unique_ptr<hdf5::Element<double>> box;
        std::unique_ptr<hdf5::Element<float>>  position;
        std::unique_ptr<hdf5::Element<float>>  velocity;
        std::unique_ptr<hdf5::Element<float>>  force;
        std::unique_ptr<hdf5::Element<float>>  charge;
        std::unique_ptr<hdf5::Element<double>> potentialEnergy;

        h5md::FrameValues values;

        Impl(const std::string &filename, bool overwrite, double timeStepInFs);

        void init(const Frame &frame);
        void write(const Frame &frame, std::size_t step);
    };

    /**
     * @brief create the file and write the H5MD header
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     * @param timeStepInFs
     */
    H5mdOutput::Impl::Impl(
        const std::string &filename,
        bool               overwrite,
        double             timeStepInFs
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
          timeStep(timeStepInFs)
    {
        const std::string name{h5md::NAME_ATTRIBUTE};
        const std::string version{h5md::VERSION_ATTRIBUTE};
        const std::string program{h5md::PROGRAM};

        const auto h5mdGroup =
            hdf5::createGroup(file.get(), std::string{h5md::H5MD_GROUP});
        hdf5::writeAttribute(
            h5mdGroup.get(),
            version,
            std::vector<int>{h5md::VERSION_MAJOR, h5md::VERSION_MINOR}
        );

        const auto author =
            hdf5::createGroup(h5mdGroup.get(), std::string{h5md::AUTHOR_GROUP});
        hdf5::writeAttribute(author.get(), name, program);

        const auto creator = hdf5::createGroup(
            h5mdGroup.get(),
            std::string{h5md::CREATOR_GROUP}
        );
        hdf5::writeAttribute(creator.get(), name, program);
        hdf5::writeAttribute(
            creator.get(),
            version,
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

        const auto particles =
            hdf5::createGroup(file.get(), std::string{h5md::PARTICLES_GROUP});
        const auto all =
            hdf5::createGroup(particles.get(), std::string{h5md::ALL_GROUP});
        hdf5::writeDataset(
            all.get(),
            std::string{h5md::SPECIES},
            h5md::species(frame)
        );

        const auto boxGroup =
            hdf5::createGroup(all.get(), std::string{h5md::BOX_GROUP});
        hdf5::writeAttribute(
            boxGroup.get(),
            std::string{h5md::DIMENSION_ATTRIBUTE},
            std::vector<int>{h5md::BOX_DIMENSION}
        );
        hdf5::writeAttribute(
            boxGroup.get(),
            std::string{h5md::BOUNDARY_ATTRIBUTE},
            h5md::boundary()
        );

        const auto nAtomsShape = static_cast<hsize_t>(nAtoms);

        box = std::make_unique<hdf5::Element<double>>(
            boxGroup.get(),
            h5md::BOX_EDGES,
            H5T_IEEE_F64LE,
            hdf5::Shape{3, 3}
        );
        position = std::make_unique<hdf5::Element<float>>(
            all.get(),
            h5md::POSITION,
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3}
        );
        velocity = std::make_unique<hdf5::Element<float>>(
            all.get(),
            h5md::VELOCITY,
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3}
        );
        force = std::make_unique<hdf5::Element<float>>(
            all.get(),
            h5md::FORCE,
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape, 3}
        );
        charge = std::make_unique<hdf5::Element<float>>(
            all.get(),
            h5md::CHARGE,
            H5T_IEEE_F32LE,
            hdf5::Shape{nAtomsShape}
        );

        const auto observables =
            hdf5::createGroup(file.get(), std::string{h5md::OBSERVABLES_GROUP});
        potentialEnergy = std::make_unique<hdf5::Element<double>>(
            observables.get(),
            h5md::POTENTIAL_ENERGY,
            H5T_IEEE_F64LE,
            hdf5::Shape{}
        );

        const auto parameters =
            hdf5::createGroup(file.get(), std::string{h5md::PARAMETERS_GROUP});
        hdf5::writeDataset(
            parameters.get(),
            std::string{h5md::ATOM_NAMES},
            h5md::atomNames(frame)
        );
    }

    /**
     * @brief append one frame to every element and flush the file
     *
     * @param frame
     * @param step
     *
     * @throw InputFileException if the number of atoms changed
     */
    void H5mdOutput::Impl::write(const Frame &frame, std::size_t step)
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
        const auto time      = static_cast<double>(step) * timeStep;

        values.fill(frame);
        box->append(stepValue, time, values.boxEdges);
        position->append(stepValue, time, values.position);
        velocity->append(stepValue, time, values.velocity);
        force->append(stepValue, time, values.force);
        charge->append(stepValue, time, values.charge);
        potentialEnergy->append(stepValue, time, values.potentialEnergy);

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
        const std::string &filename,
        bool               overwrite,
        double             timeStep
    )
    {
        if (!overwrite && std::filesystem::exists(filename))
        {
            throw exc::InputFileException(
                "File already exists - filename = " + filename
            );
        }

        _impl = std::make_unique<Impl>(filename, overwrite, timeStep);
    }

    /**
     * @brief append one frame
     *
     * @param frame
     * @param step
     */
    void H5mdOutput::write(const Frame &frame, size_t step)
    {
        _impl->write(frame, step);
    }

}   // namespace out

#else   // WITH_HDF5

namespace out
{
    struct H5mdOutput::Impl
    {
    };

    /**
     * @brief without HDF5 there is no file; EngineOutput::openH5mdOutput
     * refuses traj_format = h5md before
     */
    H5mdOutput::H5mdOutput(
        const std::string & /*filename*/,
        bool /*overwrite*/,
        double /*timeStep*/
    )
    {
    }

    /**
     * @brief without HDF5 there is no file to write to
     */
    void H5mdOutput::write(const Frame & /*frame*/, size_t /*step*/) {}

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
