#ifndef OUTPUT__TRAJ_OUTPUT_HPP
#define OUTPUT__TRAJ_OUTPUT_HPP

#include <memory>

#include "unit_types.hpp"

class OutputFileSettings;

namespace out
{
    class PlainTrajectoryOutput;
    class ExtxyzOutput;
    class H5mdOutput;
    class AseTrajOutput;
    struct Frame;

    /**
     * @brief Class responsible for managing trajectory output based on the
     * provided settings.
     *
     * This class encapsulates different types of trajectory outputs such as
     * plain text, EXTXYZ, H5MD, and ASE formats. It initializes the appropriate
     * output handlers based on the settings provided during construction.
     */
    class TrajOutput
    {
       private:
        std::unique_ptr<PlainTrajectoryOutput> _positionOutput;
        std::unique_ptr<PlainTrajectoryOutput> _velocityOutput;
        std::unique_ptr<PlainTrajectoryOutput> _forceOutput;
        std::unique_ptr<PlainTrajectoryOutput> _chargeOutput;

        std::unique_ptr<out::ExtxyzOutput>  _extxyzOutput;
        std::unique_ptr<out::H5mdOutput>    _h5mdOutput;
        std::unique_ptr<out::AseTrajOutput> _aseTrajOutput;

       public:
        explicit TrajOutput(const OutputFileSettings& settings);

        void writeFrame(
            const Frame&               frame,
            size_t                     step,
            bool                       metadata,
            const std::optional<Time>& finalTime
        );
    };
}   // namespace out

#endif   // OUTPUT__TRAJ_OUTPUT_HPP
