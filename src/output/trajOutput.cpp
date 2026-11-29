#include "trajOutput.hpp"

#include "aseTrajOutput.hpp"
#include "enums/file.hpp"
#include "extxyzOutput.hpp"
#include "fileInfo.hpp"
#include "h5mdOutput.hpp"
#include "outputFileSettings.hpp"
#include "plainTrajectoryOutput.hpp"

namespace out
{
    /**
     * @brief Construct a new Traj Output object based on the provided settings.
     *
     * @param settings
     */
    TrajOutput::TrajOutput(const OutputFileSettings& settings)
    {
        switch (settings.get_trajFormat())
        {
            case TrajectoryFormat::XYZ:
                _positionOutput = std::make_unique<PlainTrajectoryOutput>(
                    settings.getFileName(PositionFile)
                );
                _velocityOutput = std::make_unique<PlainTrajectoryOutput>(
                    settings.getFileName(VelocityFile)
                );
                _forceOutput = std::make_unique<PlainTrajectoryOutput>(
                    settings.getFileName(ForceFile)
                );
                _chargeOutput = std::make_unique<PlainTrajectoryOutput>(
                    settings.getFileName(ChargeFile)
                );
                break;
            case TrajectoryFormat::EXTXYZ:
                _extxyzOutput = std::make_unique<ExtxyzOutput>(
                    settings.getFileName(ExtXYZFile)
                );
                break;
            case TrajectoryFormat::H5MD:
                _h5mdOutput = std::make_unique<H5mdOutput>(
                    settings.getFileName(H5MDFile),
                    settings.get_overwriteOutputFiles()
                );
                break;
            case TrajectoryFormat::ASE:
                _aseTrajOutput = std::make_unique<AseTrajOutput>(
                    settings.getFileName(ASEFile)
                );
                break;
        }
    }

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
        else
        {
            _positionOutput->writeXyz(frame, step, metadata);
            _velocityOutput->writeVelocities(frame, step, metadata);
            _forceOutput->writeForces(frame, step, metadata);
            _chargeOutput->writeCharges(frame, step, metadata);
        }
    }
}   // namespace out
