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

#include "trajOutput.hpp"

#include "aseTrajOutput.hpp"
#include "enums/file.hpp"
#include "exceptions.hpp"
#include "extxyzOutput.hpp"
#include "fileInfo.hpp"
#include "h5mdOutput.hpp"
#include "outputFileSettings.hpp"
#include "plainTrajectoryOutput.hpp"
#include "zarrOutput.hpp"

namespace out
{
    /**
     * @brief Construct a new Traj Output object based on the provided settings.
     *
     * @param settings
     * @param unitSettings units of the trajectory files, only referenced, so
     * they must outlive this object
     */
    TrajOutput::TrajOutput(
        const OutputFileSettings& settings,
        const UnitSettings&       unitSettings
    )
        : _positionOutput(
              std::make_unique<PlainTrajectoryOutput>(
                  settings.getFileName(PositionFile),
                  unitSettings
              )
          ),
          _velocityOutput(
              std::make_unique<PlainTrajectoryOutput>(
                  settings.getFileName(VelocityFile),
                  unitSettings
              )
          ),
          _forceOutput(
              std::make_unique<PlainTrajectoryOutput>(
                  settings.getFileName(ForceFile),
                  unitSettings
              )
          ),
          _chargeOutput(
              std::make_unique<PlainTrajectoryOutput>(
                  settings.getFileName(ChargeFile),
                  unitSettings
              )
          )
    {
        switch (settings.get_trajFormat())
        {
            case TrajectoryFormat::XYZ: break;
            case TrajectoryFormat::EXTXYZ:
                _extxyzOutput = std::make_unique<ExtxyzOutput>(
                    settings.getFileName(ExtXYZFile),
                    unitSettings
                );
                break;
            case TrajectoryFormat::H5MD:
                if (!H5mdOutput::available())
                {
                    throw exc::CompileTimeException(
                        "traj_format = h5md needs PQ built with "
                        "-DBUILD_WITH_HDF5=ON"
                    );
                }

                _h5mdOutput = std::make_unique<H5mdOutput>(
                    settings.getFileName(H5MDFile),
                    settings.get_overwriteOutputFiles(),
                    unitSettings
                );
                break;
            case TrajectoryFormat::ASE:
                _aseTrajOutput = std::make_unique<AseTrajOutput>(
                    settings.getFileName(ASEFile),
                    unitSettings
                );
                break;
            case TrajectoryFormat::ZARR:
                _zarrOutput = std::make_unique<ZarrOutput>(
                    settings.getFileName(ZarrFile),
                    settings.get_overwriteOutputFiles(),
                    unitSettings
                );
                break;
        }
    }

    TrajOutput::~TrajOutput() = default;

    /**
     * @brief write a single frame to the appropriate trajectory output
     *
     * @param frame the frame to write
     * @param step the simulation step corresponding to this frame
     * @param metadata whether to include step metadata
     * @param finalTime the simulation time corresponding to this frame, if
     * available
     */
    void TrajOutput::writeFrame(
        const Frame&               frame,
        size_t                     step,
        bool                       metadata,
        const std::optional<Time>& finalTime
    )
    {
        if (_extxyzOutput)
        {
            _extxyzOutput->write(frame, step);
        }
        else if (_h5mdOutput)
        {
            if (!finalTime.has_value())
            {
                throw std::runtime_error(
                    "Final time must be provided for H5MD output"
                );
            }
            _h5mdOutput->write(frame, step, *finalTime);
        }
        else if (_aseTrajOutput)
        {
            _aseTrajOutput->write(frame, step);
        }
        else if (_zarrOutput)
        {
            if (!finalTime.has_value())
            {
                throw exc::InternalException(
                    "Final time must be provided for Zarr output"
                );
            }
            _zarrOutput->write(frame, step, *finalTime);
        }
        else
        {
            writePositions(frame, step, metadata);
            writeVelocities(frame, step, metadata);
            writeForces(frame, step, metadata);
            writeCharges(frame, step, metadata);
        }
    }

    /**
     * @brief write the positions to the plain xyz file
     *
     * @param frame
     * @param step
     * @param metadata whether to include step metadata
     */
    void TrajOutput::writePositions(
        const Frame& frame,
        size_t       step,
        bool         metadata
    )
    {
        _positionOutput->writeXyz(frame, step, metadata);
    }

    /**
     * @brief write the velocities to the plain velocity file
     *
     * @param frame
     * @param step
     * @param metadata whether to include step metadata
     */
    void TrajOutput::writeVelocities(
        const Frame& frame,
        size_t       step,
        bool         metadata
    )
    {
        _velocityOutput->writeVelocities(frame, step, metadata);
    }

    /**
     * @brief write the forces to the plain force file
     *
     * @param frame
     * @param step
     * @param metadata whether to include step metadata
     */
    void TrajOutput::writeForces(const Frame& frame, size_t step, bool metadata)
    {
        _forceOutput->writeForces(frame, step, metadata);
    }

    /**
     * @brief write the charges to the plain charge file
     *
     * @param frame
     * @param step
     * @param metadata whether to include step metadata
     */
    void TrajOutput::writeCharges(
        const Frame& frame,
        size_t       step,
        bool         metadata
    )
    {
        _chargeOutput->writeCharges(frame, step, metadata);
    }

    /**
     * @brief close all plain trajectory files and write the last frames of
     * the Zarr store
     */
    void TrajOutput::close()
    {
        _positionOutput->close();
        _velocityOutput->close();
        _forceOutput->close();
        _chargeOutput->close();

        if (_zarrOutput)
        {
            _zarrOutput->close();
        }
    }
}   // namespace out
