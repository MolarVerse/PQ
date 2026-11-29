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
#include "exceptions.hpp"
#include "fileExtensions.hpp"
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
#include "trajectoryOutput.hpp"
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
     */
    EngineOutput::EngineOutput(
        const OutputFileSettings &outputFileSettings,
        const ReferenceSettings  &referenceSettings
    )
        : _outputFileSettings(outputFileSettings),
          _energyOutput(
              std::make_unique<out::EnergyOutput>(
                  DefaultFiles::getDefaultFileName(EnergyFile)
              )
          ),
          _instantEnergyOutput(
              std::make_unique<out::EnergyOutput>(
                  DefaultFiles::getDefaultFileName(InstEnFile)
              )
          ),
          _infoOutput(
              std::make_unique<out::InfoOutput>(
                  DefaultFiles::getDefaultFileName(InfoFile)
              )
          ),
          _xyzOutput(
              std::make_unique<out::TrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(PositionFile)
              )
          ),
          _xyzHybridCenterOutput(
              std::make_unique<out::TrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(HybridCenterFile)
              )
          ),
          _velOutput(
              std::make_unique<out::TrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(VelocityFile)
              )
          ),
          _forceOutput(
              std::make_unique<out::TrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(ForceFile)
              )
          ),
          _chargeOutput(
              std::make_unique<out::TrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(ChargeFile)
              )
          ),
          _rstFileOutput(
              std::make_unique<out::RstFileOutput>(
                  DefaultFiles::getDefaultFileName(RestartFile)
              )
          ),
          _logOutput(
              std::make_unique<out::LogOutput>(
                  DefaultFiles::getDefaultFileName(LogFile)
              )
          ),
          _stdoutOutput(std::make_unique<out::StdoutOutput>("default.stdout")),
          _momentumOutput(
              std::make_unique<out::MomentumOutput>(
                  DefaultFiles::getDefaultFileName(MomentumFile)
              )
          ),
          _virialOutput(
              std::make_unique<out::VirialOutput>(
                  DefaultFiles::getDefaultFileName(VirialFile)
              )
          ),
          _stressOutput(
              std::make_unique<out::StressOutput>(
                  DefaultFiles::getDefaultFileName(StressFile)
              )
          ),
          _boxFileOutput(
              std::make_unique<out::BoxFileOutput>(
                  DefaultFiles::getDefaultFileName(BoxFile)
              )
          ),
          _optOutput(
              std::make_unique<out::OptOutput>(
                  DefaultFiles::getDefaultFileName(OptimizationFile)
              )
          ),
          _rpmdRstFileOutput(
              std::make_unique<out::RingPolymerRestartFileOutput>(
                  DefaultFiles::getDefaultFileName(RpmdRestartFile)
              )
          ),
          _rpmdXyzOutput(
              std::make_unique<out::RingPolymerTrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(RpmdPositionFile)
              )
          ),
          _rpmdVelOutput(
              std::make_unique<out::RingPolymerTrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(RpmdVelocityFile)
              )
          ),
          _rpmdForceOutput(
              std::make_unique<out::RingPolymerTrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(RpmdForceFile)
              )
          ),
          _rpmdChargeOutput(
              std::make_unique<out::RingPolymerTrajectoryOutput>(
                  DefaultFiles::getDefaultFileName(RpmdChargeFile)
              )
          ),
          _rpmdEnergyOutput(
              std::make_unique<out::RingPolymerEnergyOutput>(
                  DefaultFiles::getDefaultFileName(RpmdEnergyFile)
              )
          ),
          _timingsOutput(
              std::make_unique<out::TimingsOutput>(
                  DefaultFiles::getDefaultFileName(TimingsFile)
              )
          ),
          _referencesOutput(referenceSettings)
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
        _energyOutput->write(step, physicalData, settings);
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
        _instantEnergyOutput->write(step, physicalData, settings);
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
        _momentumOutput->write(step, physicalData);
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
        _xyzOutput->writeXyz(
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
        _xyzHybridCenterOutput->writeHybridCenterXyz(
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
        _velOutput->writeVelocities(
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
        _forceOutput->writeForces(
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
        _chargeOutput->writeCharges(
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
        _rstFileOutput->write(frame, step, finalTime);
    }

    /**
     * @brief write every MD frame to an H5MD file instead of the xyz,
     * velocity, force and charge files
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     *
     * @throw CompileTimeException if PQ was built without HDF5
     */
    void EngineOutput::openH5mdOutput(
        const std::string &filename,
        bool               overwrite
    )
    {
        if (!out::H5mdOutput::available())
            throw exc::CompileTimeException(
                "traj_format = h5md needs PQ built with -DBUILD_WITH_HDF5=ON"
            );

        _h5mdOutput = std::make_unique<out::H5mdOutput>(filename, overwrite);
    }

    /**
     * @brief write every MD frame to an ASE trajectory file instead of the
     * xyz, velocity, force and charge files
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     */
    void EngineOutput::openAseTrajOutput(
        const std::string &filename,
        bool               overwrite
    )
    {
        _aseTrajOutput = std::make_unique<out::AseTrajOutput>(filename);
        _aseTrajOutput->setFilename(filename, overwrite);
    }

    /**
     * @brief write every MD frame to an extxyz file instead of the xyz,
     * velocity, force and charge files
     *
     * @param filename
     * @param overwrite whether an existing file may be replaced
     */
    void EngineOutput::openExtxyzOutput(
        const std::string &filename,
        bool               overwrite
    )
    {
        _extxyzOutput = std::make_unique<out::ExtxyzOutput>(filename);
        _extxyzOutput->setFilename(filename, overwrite);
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
     * @param potentialEnergy written to the extxyz, H5MD and ASE files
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
            _logOutput->writeInfo(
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
     * or one extxyz, H5MD or ASE file) and the restart file of one frame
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
        if (_extxyzOutput)
        {
            _extxyzOutput->write(frame, step);
        }
        else if (_h5mdOutput)
        {
            if (!finalTime.has_value())
            {
                throw exc::InternalException(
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
            _xyzOutput->writeXyz(frame, step, metadata);
            _velOutput->writeVelocities(frame, step, metadata);
            _forceOutput->writeForces(frame, step, metadata);
            _chargeOutput->writeCharges(frame, step, metadata);
        }

        // ATTENTION WITH NON MD SIMULATIONS: the finalTime parameter may be
        // std::nullopt, indicating that there is no well-defined simulation
        // time for this frame.
        _rstFileOutput->write(frame, step, finalTime);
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
        _rstFileOutput->write(out::Frame{simulationBox}, step, std::nullopt);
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
        _virialOutput->write(step, physicalData);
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
        _stressOutput->write(step, physicalData);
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
        _boxFileOutput->write(step, simulationBox);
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
        _optOutput->write(step, optimizer);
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
        _rpmdRstFileOutput->write(beads);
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
        _rpmdXyzOutput->writeXyz(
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
        _rpmdVelOutput->writeVelocities(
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
        _rpmdForceOutput->writeForces(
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
        _rpmdChargeOutput->writeCharges(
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
        _rpmdEnergyOutput->write(step, dataVector);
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
        _timingsOutput->write();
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

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief getter for energy output
     *
     * @return EnergyOutput
     */
    out::EnergyOutput &EngineOutput::getEnergyOutput()
    {
        return *_energyOutput;
    }

    /**
     * @brief getter for instant energy output
     *
     * @return EnergyOutput
     */
    out::EnergyOutput &EngineOutput::getInstantEnergyOutput()
    {
        return *_instantEnergyOutput;
    }

    /**
     * @brief getter for momentum output
     *
     * @return MomentumOutput
     */
    out::MomentumOutput &EngineOutput::getMomentumOutput()
    {
        return *_momentumOutput;
    }

    /**
     * @brief getter for xyz output
     *
     * @return TrajectoryOutput
     */
    out::TrajectoryOutput &EngineOutput::getXyzOutput() { return *_xyzOutput; }

    /**
     * @brief getter for hybrid center xyz output
     *
     * @return TrajectoryOutput
     */
    out::TrajectoryOutput &EngineOutput::getXyzHybridCenterOutput()
    {
        return *_xyzHybridCenterOutput;
    }

    /**
     * @brief getter for velocity output
     *
     * @return TrajectoryOutput
     */
    out::TrajectoryOutput &EngineOutput::getVelOutput() { return *_velOutput; }

    /**
     * @brief getter for force output
     *
     * @return TrajectoryOutput
     */
    out::TrajectoryOutput &EngineOutput::getForceOutput()
    {
        return *_forceOutput;
    }

    /**
     * @brief getter for charge output
     *
     * @return TrajectoryOutput
     */
    out::TrajectoryOutput &EngineOutput::getChargeOutput()
    {
        return *_chargeOutput;
    }

    /**
     * @brief getter for log output
     *
     * @return LogOutput
     */
    out::LogOutput &EngineOutput::getLogOutput() { return *_logOutput; }

    /**
     * @brief getter for stdout output
     *
     * @return StdoutOutput
     */
    out::StdoutOutput &EngineOutput::getStdoutOutput()
    {
        return *_stdoutOutput;
    }

    /**
     * @brief getter for restart file output
     *
     * @return RstFileOutput
     */
    out::RstFileOutput &EngineOutput::getRstFileOutput()
    {
        return *_rstFileOutput;
    }

    /**
     * @brief getter for info output
     *
     * @return InfoOutput
     */
    out::InfoOutput &EngineOutput::getInfoOutput() { return *_infoOutput; }

    /**
     * @brief getter for virial output
     *
     * @return VirialOutput
     */
    out::VirialOutput &EngineOutput::getVirialOutput()
    {
        return *_virialOutput;
    }

    /**
     * @brief getter for stress output
     *
     * @return StressOutput
     */
    out::StressOutput &EngineOutput::getStressOutput()
    {
        return *_stressOutput;
    }

    /**
     * @brief getter for box file output
     *
     * @return BoxFileOutput
     */
    out::BoxFileOutput &EngineOutput::getBoxFileOutput()
    {
        return *_boxFileOutput;
    }

    /**
     * @brief getter for optimizer output
     *
     * @return OptOutput
     */
    out::OptOutput &EngineOutput::getOptOutput() { return *_optOutput; }

    /**
     * @brief getter for ring polymer restart file output
     *
     * @return RPMDRestartFileOutput
     */
    out::RingPolymerRestartFileOutput &EngineOutput::
        getRingPolymerRstFileOutput()
    {
        return *_rpmdRstFileOutput;
    }

    /**
     * @brief getter for ring polymer trajectory xyz output
     *
     * @return RPMDTrajectoryOutput
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerXyzOutput()
    {
        return *_rpmdXyzOutput;
    }

    /**
     * @brief getter for ring polymer trajectory velocity output
     *
     * @return RPMDTrajectoryOutput
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerVelOutput()
    {
        return *_rpmdVelOutput;
    }

    /**
     * @brief getter for ring polymer trajectory force output
     *
     * @return RPMDTrajectoryOutput
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerForceOutput()
    {
        return *_rpmdForceOutput;
    }

    /**
     * @brief getter for ring polymer trajectory charge output
     *
     * @return RPMDTrajectoryOutput
     */
    out::RingPolymerTrajectoryOutput &EngineOutput::getRingPolymerChargeOutput()
    {
        return *_rpmdChargeOutput;
    }

    /**
     * @brief getter for ring polymer energy output
     *
     * @return RPMDEnergyOutput
     */
    out::RingPolymerEnergyOutput &EngineOutput::getRingPolymerEnergyOutput()
    {
        return *_rpmdEnergyOutput;
    }

    /**
     * @brief getter for timings output
     *
     * @return TimingsOutput
     */
    out::TimingsOutput &EngineOutput::getTimingsOutput()
    {
        return *_timingsOutput;
    }

}   // namespace engine
