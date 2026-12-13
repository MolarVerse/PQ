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

#include "engineOutput.hpp"

#include <memory>
#include <optional>
#include <utility>

#include "boxOutput.hpp"
#include "energyOutput.hpp"
#include "fileInfo.hpp"
#include "frame.hpp"
#include "globalTimer.hpp"
#include "hybridConfigurator.hpp"
#include "infoOutput.hpp"
#include "logOutput.hpp"
#include "momentumOutput.hpp"
#include "optOutput.hpp"
#include "outputFileSettings.hpp"
#include "ringPolymerEnergyOutput.hpp"
#include "ringPolymerRestartFileOutput.hpp"
#include "ringPolymerTrajectoryOutput.hpp"
#include "rstFileOutput.hpp"
#include "simulationBox.hpp"
#include "stdoutOutput.hpp"
#include "stressOutput.hpp"
#include "systemMemory.hpp"
#include "timingsOutput.hpp"
#include "virialOutput.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace engine
{

    /**
     * @brief constructor
     *
     * @param outputFileSettings
     * @param referenceSettings
     * @param unitSettings units of the output files, only referenced, so they
     * must outlive the output
     */
    EngineOutput::EngineOutput(
        const OutputFileSettings &outputFileSettings,
        const ReferenceSettings  &referenceSettings,
        const UnitSettings       &unitSettings
    )
        : _outputFileSettings(outputFileSettings),
          _energyOutput(outputFileSettings.getFileName(EnergyFile)),
          _instantEnergyOutput(outputFileSettings.getFileName(InstEnFile)),
          _infoOutput(outputFileSettings.getFileName(InfoFile)),
          _trajOutput(outputFileSettings, unitSettings),
          _xyzHybridCenterOutput(
              outputFileSettings.getFileName(HybridCenterFile),
              unitSettings
          ),
          _rstFileOutput(outputFileSettings.getFileName(RestartFile)),
          _logOutput(outputFileSettings.getFileName(LogFile)),
          _stdoutOutput("stdout"),
          _momentumOutput(
              outputFileSettings.getFileName(MomentumFile),
              unitSettings
          ),
          _virialOutput(
              outputFileSettings.getFileName(VirialFile),
              unitSettings
          ),
          _stressOutput(
              outputFileSettings.getFileName(StressFile),
              unitSettings
          ),
          _boxFileOutput(outputFileSettings.getFileName(BoxFile)),
          _optOutput(outputFileSettings.getFileName(OptimizationFile)),
          _rpmdRstFileOutput(outputFileSettings.getFileName(RpmdRestartFile)),
          _rpmdXyzOutput(outputFileSettings.getFileName(RpmdPositionFile)),
          _rpmdVelOutput(outputFileSettings.getFileName(RpmdVelocityFile)),
          _rpmdForceOutput(outputFileSettings.getFileName(RpmdForceFile)),
          _rpmdChargeOutput(outputFileSettings.getFileName(RpmdChargeFile)),
          _rpmdEnergyOutput(outputFileSettings.getFileName(RpmdEnergyFile)),
          _timingsOutput(outputFileSettings.getFileName(TimingsFile)),
          _referencesOutput(referenceSettings),
          _cvOutput(outputFileSettings.getFileName(CvFile))
    {
    }

    /**
     * @brief wrapper for energy file output function
     *
     * @param step
     * @param physicalData
     * @param settings The simulation settings containing relevant configuration
     * for output.
     */
    void EngineOutput::writeEnergyFile(
        size_t                            step,
        const physicalData::PhysicalData &physicalData,
        const Settings                   &settings
    )
    {
        auto _ = scopedTimer(TimerId::Output, "EnergyOutput");
        _energyOutput.write(step, physicalData, settings);
    }

    /**
     * @brief wrapper for instant energy file output function
     *
     * @param step The current simulation step.
     * @param physicalData The physical data of the system at the current step.
     * @param settings The simulation settings containing relevant configuration
     * for output.
     */
    void EngineOutput::writeInstantEnergyFile(
        size_t                            step,
        const physicalData::PhysicalData &physicalData,
        const Settings                   &settings
    )
    {
        auto _ = scopedTimer(TimerId::Output, "InstantEnergyOutput");
        _instantEnergyOutput.write(step, physicalData, settings);
    }

    /**
     * @brief wrapper for CV file output function
     *
     * @param step The current simulation step.
     * @param simulationTime The current simulation time.
     * @param biasManager The bias manager holding the CVs and biases.
     */
    void EngineOutput::writeCvFile(
        size_t                 step,
        const Time            &simulationTime,
        const cv::BiasManager &biasManager
    )
    {
        auto _ = scopedTimer(TimerId::Output, "CvOutput");
        _cvOutput.write(step, simulationTime, biasManager);
    }

    /**
     * @brief wrapper for momentum file output function
     *
     * @param step
     * @param physicalData
     */
    void EngineOutput::writeMomentumFile(
        size_t                            step,
        const physicalData::PhysicalData &physicalData
    )
    {
        auto _ = scopedTimer(TimerId::Output, "MomentumOutput");
        _momentumOutput.write(step, physicalData);
    }

    /**
     * @brief wrapper for xyz file output function
     *
     * @param frame
     * @param step
     */
    void EngineOutput::writeXyzFile(const out::Frame &frame, size_t step)
    {
        auto _ = scopedTimer(TimerId::Output, "TrajectoryOutput");
        _trajOutput.writePositions(
            frame,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for hybrid center xyz file output function
     *
     * @param configurator
     * @param step
     */
    void EngineOutput::writeHybridCenterXyzFile(
        const configurator::HybridConfigurator &configurator,
        size_t                                  step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "TrajectoryOutput");
        _xyzHybridCenterOutput.writeHybridCenterXyz(
            configurator,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for velocity file output function
     *
     * @param frame
     * @param step
     */
    void EngineOutput::writeVelFile(const out::Frame &frame, size_t step)
    {
        auto _ = scopedTimer(TimerId::Output, "TrajectoryOutput");
        _trajOutput.writeVelocities(
            frame,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for force file output function
     *
     * @param frame
     * @param step
     */
    void EngineOutput::writeForceFile(const out::Frame &frame, size_t step)
    {
        auto _ = scopedTimer(TimerId::Output, "TrajectoryOutput");
        _trajOutput.writeForces(
            frame,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for charge file output function
     *
     * @param frame
     * @param step
     */
    void EngineOutput::writeChargeFile(const out::Frame &frame, size_t step)
    {
        auto _ = scopedTimer(TimerId::Output, "TrajectoryOutput");
        _trajOutput.writeCharges(
            frame,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for restart file output function
     *
     * @param frame the frame to be written to the restart file
     * @param step the current MD step
     * @param finalTime the simulation time corresponding to this frame, if
     * available
     */
    void EngineOutput::writeRstFile(
        const out::Frame &frame,
        size_t            step,
        const Time       &finalTime
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RstFileOutput");
        _rstFileOutput.write(frame, step, finalTime);
    }

    /**
     * @brief write the xyz, velocity, force, charge and restart files of one
     * MD frame, on the writer thread if async output is on
     *
     * @details the writer thread is created on the first frame, unless async
     * output is off or the queued frames would not fit in memory. It does not
     * use the global timer, which is not thread-safe; FrameOutput measures
     * what output costs the MD thread.
     *
     * @param simulationBox
     * @param thermostat
     * @param step
     * @param potentialEnergy written to the extxyz, H5MD, ASE and Zarr files
     * @param finalTime
     *
     * @throw the first error of an earlier frame write
     */
    void EngineOutput::writeFrame(
        const molsys::SimulationBox  &simulationBox,
        const thermostat::Thermostat &thermostat,
        size_t                        step,
        const EnergyPerMol           &potentialEnergy,
        const std::optional<Time>    &finalTime
    )
    {
        if (!_frameWriterChecked)
        {
            _frameWriterChecked = true;
            _startFrameWriter(simulationBox.getNumberOfAtoms());
        }

        auto _ = scopedTimer(TimerId::Output, "FrameOutput");

        auto frame            = out::Frame{simulationBox, thermostat};
        frame.potentialEnergy = potentialEnergy;

        const auto metadata = _outputFileSettings->get_includeOutputMetadata();

        if (!_frameWriter)
        {
            _writeFrame(frame, step, metadata, finalTime);
            return;
        }

        _frameWriter->submit(
            [this, frame = std::move(frame), step, metadata, finalTime]
            { _writeFrame(frame, step, metadata, finalTime); }
        );
    }

    /**
     * @brief whether the queued frames and the text being formatted fit in
     * half of the available memory
     *
     * @param nAtoms
     * @param availableMemory in bytes, nothing if unknown
     *
     * @return true if unknown, as most systems have enough
     */
    bool EngineOutput::asyncOutputFits(
        std::size_t                nAtoms,
        std::optional<std::size_t> availableMemory
    )
    {
        if (!availableMemory)
            return true;

        // queued frames plus the one being built, and the text of one file
        // (about 160 bytes per atom), held twice while it is copied out of
        // the string stream
        constexpr std::size_t framesInMemory   = _frameCapacity + 1;
        constexpr std::size_t textBytesPerAtom = 320;

        const auto needed =
            nAtoms *
            (framesInMemory * sizeof(out::Frame::Atom) + textBytesPerAtom);

        return needed <= *availableMemory / 2;
    }

    /**
     * @brief create the writer thread if async output is on and fits in
     * memory
     *
     * @param nAtoms
     */
    void EngineOutput::_startFrameWriter(std::size_t nAtoms)
    {
        if (!_outputFileSettings->get_asyncOutput())
            return;

        if (!asyncOutputFits(nAtoms, utilities::availableMemory()))
        {
            _logOutput.writeInfo(
                "Not enough free memory for async output: trajectory and "
                "restart files are written before the next step."
            );
            return;
        }

        _frameWriter =
            std::make_unique<utilities::SerialWorker>(_frameCapacity);
    }

    /**
     * @brief write the trajectory files (xyz, velocity, force and charge,
     * or one extxyz, H5MD, ASE or Zarr file) and the restart file of one
     * frame
     *
     * @param frame
     * @param step
     * @param metadata whether to include step metadata
     * @param finalTime the simulation time corresponding to this frame, if
     * available
     */
    void EngineOutput::_writeFrame(
        const out::Frame          &frame,
        size_t                     step,
        bool                       metadata,
        const std::optional<Time> &finalTime
    )
    {
        _trajOutput.writeFrame(frame, step, metadata, finalTime);

        // ATTENTION WITH NON MD SIMULATIONS: the finalTime parameter may be
        // std::nullopt, indicating that there is no well-defined simulation
        // time for this frame.
        _rstFileOutput.write(frame, step, finalTime);
    }

    /**
     * @brief block until all queued frames are written
     *
     * @throw the first error of a frame write
     */
    void EngineOutput::waitForFrames()
    {
        if (!_frameWriter)
            return;

        auto _ = scopedTimer(TimerId::Output, "FrameOutput");
        _frameWriter->wait();
    }

    /**
     * @brief wrapper for restart file output function
     *
     * @param simulationBox
     * @param step
     */
    void EngineOutput::writeOptRstFile(
        molsys::SimulationBox &simulationBox,
        size_t                 step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RstFileOutput");
        _rstFileOutput.write(out::Frame{simulationBox}, step, std::nullopt);
    }

    /**
     * @brief wrapper for virial file output function
     *
     * @param step
     * @param physicalData
     */
    void EngineOutput::writeVirialFile(
        size_t                            step,
        const physicalData::PhysicalData &physicalData
    )
    {
        auto _ = scopedTimer(TimerId::Output, "VirialOutput");
        _virialOutput.write(step, physicalData);
    }

    /**
     * @brief wrapper for stress file output function
     *
     * @param step
     * @param physicalData
     */
    void EngineOutput::writeStressFile(
        size_t                            step,
        const physicalData::PhysicalData &physicalData
    )
    {
        auto _ = scopedTimer(TimerId::Output, "StressOutput");
        _stressOutput.write(step, physicalData);
    }

    /**
     * @brief wrapper for box file output function
     *
     * @param step
     * @param simulationBox
     */
    void EngineOutput::writeBoxFile(
        size_t             step,
        const molsys::Box &simulationBox
    )
    {
        auto _ = scopedTimer(TimerId::Output, "BoxFileOutput");
        _boxFileOutput.write(step, simulationBox);
    }

    /**
     * @brief wrapper for optimizer output function
     *
     * @param step
     * @param optimizer
     */
    void EngineOutput::writeOptFile(
        size_t                step,
        const opt::Optimizer &optimizer
    )
    {
        auto _ = scopedTimer(TimerId::Output, "OptOutput");
        _optOutput.write(step, optimizer);
    }

    /**
     * @brief wrapper for ring polymer restart file output function
     *
     * @param beads
     */
    void EngineOutput::writeRingPolymerRstFile(
        std::vector<molsys::SimulationBox> &beads
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerRestartFileOutput");
        _rpmdRstFileOutput.write(beads);
    }

    /**
     * @brief wrapper for ring polymer xyz file output function
     *
     * @param beads
     * @param step
     */
    void EngineOutput::writeRingPolymerXyzFile(
        std::vector<molsys::SimulationBox> &beads,
        size_t                              step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerTrajectoryOutput");
        _rpmdXyzOutput.writeXyz(
            beads,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for ring polymer velocity file output function
     *
     * @param beads
     * @param step
     */
    void EngineOutput::writeRingPolymerVelFile(
        std::vector<molsys::SimulationBox> &beads,
        size_t                              step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerTrajectoryOutput");
        _rpmdVelOutput.writeVelocities(
            beads,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for ring polymer force file output function
     *
     * @param beads
     * @param step
     */
    void EngineOutput::writeRingPolymerForceFile(
        std::vector<molsys::SimulationBox> &beads,
        size_t                              step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerTrajectoryOutput");
        _rpmdForceOutput.writeForces(
            beads,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for ring polymer charge file output function
     *
     * @param beads
     * @param step
     */
    void EngineOutput::writeRingPolymerChargeFile(
        std::vector<molsys::SimulationBox> &beads,
        size_t                              step
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerTrajectoryOutput");
        _rpmdChargeOutput.writeCharges(
            beads,
            step,
            _outputFileSettings->get_includeOutputMetadata()
        );
    }

    /**
     * @brief wrapper for ring polymer energy file output function
     *
     * @param step
     * @param dataVector
     */
    void EngineOutput::writeRingPolymerEnergyFile(
        size_t                                         step,
        const std::vector<physicalData::PhysicalData> &dataVector
    )
    {
        auto _ = scopedTimer(TimerId::Output, "RingPolymerEnergyOutput");
        _rpmdEnergyOutput.write(step, dataVector);
    }

    /**
     * @brief wrapper for timings file output function
     *
     */
    void EngineOutput::writeTimingsFile()
    {
        // NOTE:
        // here is no timer applied, since the timings file is written at the
        // end of the simulation
        _timingsOutput.write();
    }

    /**
     * @brief wrapper for references file output function
     *
     */
    void EngineOutput::writeReferencesFile()
    {
        auto _ = scopedTimer(TimerId::Output, "ReferencesOutput");
        _referencesOutput.writeReferencesFile(
            _outputFileSettings->getFileName(ReferenceFile)
        );
    }

    /**
     * @brief get the energyOutput
     *
     * @return out::EnergyOutput&
     */
    out::EnergyOutput &EngineOutput::getEnergyOutput() { return _energyOutput; }

    /**
     * @brief get the instantEnergyOutput
     *
     * @return out::EnergyOutput&
     */
    out::EnergyOutput &EngineOutput::getInstantEnergyOutput()
    {
        return _instantEnergyOutput;
    }

    /**
     * @brief get the trajOutput
     *
     * @return out::TrajOutput&
     */
    out::TrajOutput &EngineOutput::getTrajOutput() { return _trajOutput; }

    /**
     * @brief get the xyzHybridCenterOutput
     *
     * @return out::PlainTrajectoryOutput&
     */
    out::PlainTrajectoryOutput &EngineOutput::getXyzHybridCenterOutput()
    {
        return _xyzHybridCenterOutput;
    }

    /**
     * @brief get the rstFileOutput
     *
     * @return out::RstFileOutput&
     */
    out::RstFileOutput &EngineOutput::getRstFileOutput()
    {
        return _rstFileOutput;
    }

    /**
     * @brief get the infoOutput
     *
     * @return out::InfoOutput&
     */
    out::InfoOutput &EngineOutput::getInfoOutput() { return _infoOutput; }

    /**
     * @brief get the logOutput
     *
     * @return out::LogOutput&
     */
    out::LogOutput &EngineOutput::getLogOutput() { return _logOutput; }

    /**
     * @brief get the stdoutOutput
     *
     * @return out::StdoutOutput&
     */
    out::StdoutOutput &EngineOutput::getStdoutOutput() { return _stdoutOutput; }

    /**
     * @brief get the momentumOutput
     *
     * @return out::MomentumOutput&
     */
    out::MomentumOutput &EngineOutput::getMomentumOutput()
    {
        return _momentumOutput;
    }

    /**
     * @brief get the virialOutput
     *
     * @return out::VirialOutput&
     */
    out::VirialOutput &EngineOutput::getVirialOutput() { return _virialOutput; }

    /**
     * @brief get the stressOutput
     *
     * @return out::StressOutput&
     */
    out::StressOutput &EngineOutput::getStressOutput() { return _stressOutput; }

    /**
     * @brief get the boxFileOutput
     *
     * @return out::BoxFileOutput&
     */
    out::BoxFileOutput &EngineOutput::getBoxFileOutput()
    {
        return _boxFileOutput;
    }

    /**
     * @brief get the optOutput
     *
     * @return out::OptOutput&
     */
    out::OptOutput &EngineOutput::getOptOutput() { return _optOutput; }

    /**
     * @brief get the rpmdRstFileOutput
     *
     * @return out::RingPolymerRestartFileOutput&
     */
    out::RingPolymerRestartFileOutput &EngineOutput::
        getRingPolymerRstFileOutput()
    {
        return _rpmdRstFileOutput;
    }

    /**
     * @brief get the rpmdXyzOutput
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerXyzOutput()
    {
        return _rpmdXyzOutput;
    }

    /**
     * @brief get the rpmdVelOutput
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerVelOutput()
    {
        return _rpmdVelOutput;
    }

    /**
     * @brief get the rpmdForceOutput
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerForceOutput()
    {
        return _rpmdForceOutput;
    }

    /**
     * @brief get the rpmdChargeOutput
     *
     * @return out::RingPolymerTrajectoryOutput&
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerChargeOutput()
    {
        return _rpmdChargeOutput;
    }

    /**
     * @brief get the rpmdEnergyOutput
     *
     * @return out::RingPolymerEnergyOutput&
     */
    out::RingPolymerEnergyOutput &EngineOutput::getRingPolymerEnergyOutput()
    {
        return _rpmdEnergyOutput;
    }

    /**
     * @brief get the timingsOutput
     *
     * @return out::TimingsOutput&
     */
    out::TimingsOutput &EngineOutput::getTimingsOutput()
    {
        return _timingsOutput;
    }

}   // namespace engine
