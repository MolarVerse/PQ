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

#ifndef OUTPUT__TRAJ_OUTPUT_HPP
#define OUTPUT__TRAJ_OUTPUT_HPP

#include <cstddef>
#include <memory>
#include <mstd/utils.hpp>
#include <optional>

#include "units/unit_types.hpp"

class OutputFileSettings;
class UnitSettings;

namespace out
{
    class PlainTrajectoryOutput;
    class ExtxyzOutput;
    class H5mdOutput;
    class AseTrajOutput;
    class ZarrOutput;
    struct Frame;

    /**
     * @brief Class responsible for managing trajectory output based on the
     * provided settings.
     *
     * @details The trajectory format selects what writeFrame writes: the
     * plain position, velocity, force and charge files, or one extxyz, H5MD,
     * ASE or Zarr file. The plain files are always available for jobs that
     * write text trajectories independent of the format (optimization,
     * hessian); files are only created when the first frame is written.
     */
    class TrajOutput
    {
       private:
        std::unique_ptr<PlainTrajectoryOutput> _positionOutput;
        std::unique_ptr<PlainTrajectoryOutput> _velocityOutput;
        std::unique_ptr<PlainTrajectoryOutput> _forceOutput;
        std::unique_ptr<PlainTrajectoryOutput> _chargeOutput;

        std::unique_ptr<ExtxyzOutput>  _extxyzOutput;
        std::unique_ptr<H5mdOutput>    _h5mdOutput;
        std::unique_ptr<AseTrajOutput> _aseTrajOutput;
        std::unique_ptr<ZarrOutput>    _zarrOutput;

       public:
        explicit TrajOutput(
            const OutputFileSettings& settings,
            const UnitSettings&       unitSettings
        );
        ~TrajOutput();

        MSTD_NO_COPY(TrajOutput)
        MSTD_NO_MOVE(TrajOutput)

        void writeFrame(
            const Frame&               frame,
            size_t                     step,
            bool                       metadata,
            const std::optional<Time>& finalTime
        );

        void writePositions(const Frame& frame, size_t step, bool metadata);
        void writeVelocities(const Frame& frame, size_t step, bool metadata);
        void writeForces(const Frame& frame, size_t step, bool metadata);
        void writeCharges(const Frame& frame, size_t step, bool metadata);

        void close();
    };
}   // namespace out

#endif   // OUTPUT__TRAJ_OUTPUT_HPP
