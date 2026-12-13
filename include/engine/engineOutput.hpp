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

#ifndef ENGINE__ENGINE_OUTPUT_HPP
#define ENGINE__ENGINE_OUTPUT_HPP

#include <cstddef>
#include <memory>
#include <mstd/types.hpp>
#include <optional>
#include <vector>

#include "aseTrajOutput.hpp"
#include "boxOutput.hpp"
#include "cvOutput.hpp"
#include "energyOutput.hpp"
#include "extxyzOutput.hpp"
#include "h5mdOutput.hpp"
#include "infoOutput.hpp"
#include "logOutput.hpp"
#include "momentumOutput.hpp"
#include "optOutput.hpp"
#include "plainTrajectoryOutput.hpp"
#include "referencesOutput.hpp"
#include "ringPolymerEnergyOutput.hpp"
#include "ringPolymerRestartFileOutput.hpp"
#include "ringPolymerTrajectoryOutput.hpp"
#include "rstFileOutput.hpp"
#include "serialWorker.hpp"
#include "stdoutOutput.hpp"
#include "stressOutput.hpp"
#include "timingsOutput.hpp"
#include "trajOutput.hpp"
#include "virialOutput.hpp"

namespace configurator
{
    class HybridConfigurator;   // forward declaration
}   // namespace configurator

namespace out
{
    struct Frame;   // forward declaration
}   // namespace out

namespace thermostat
{
    class Thermostat;   // forward declaration
}   // namespace thermostat

class OutputFileSettings;   // forward declaration
class ReferenceSettings;    // forward declaration
class UnitSettings;         // forward declaration

namespace cv
{
    class BiasManager;
}   // namespace cv

namespace engine
{
    /**
     * @class EngineOutput
     *
     * @brief contains unique pointers to all of the output classes
     *
     */
    class EngineOutput
    {
       private:
        mstd::ConstRef<OutputFileSettings> _outputFileSettings;

        out::EnergyOutput _energyOutput;
        out::EnergyOutput _instantEnergyOutput;
        out::InfoOutput   _infoOutput;
        out::TrajOutput   _trajOutput;

        out::PlainTrajectoryOutput _xyzHybridCenterOutput;
        out::RstFileOutput         _rstFileOutput;

        out::LogOutput    _logOutput;
        out::StdoutOutput _stdoutOutput;

        out::MomentumOutput _momentumOutput;
        out::VirialOutput   _virialOutput;
        out::StressOutput   _stressOutput;
        out::BoxFileOutput  _boxFileOutput;

        out::OptOutput _optOutput;

        out::RingPolymerRestartFileOutput _rpmdRstFileOutput;
        out::RingPolymerTrajectoryOutput  _rpmdXyzOutput;
        out::RingPolymerTrajectoryOutput  _rpmdVelOutput;
        out::RingPolymerTrajectoryOutput  _rpmdForceOutput;
        out::RingPolymerTrajectoryOutput  _rpmdChargeOutput;
        out::RingPolymerEnergyOutput      _rpmdEnergyOutput;

        out::TimingsOutput _timingsOutput;

        references::ReferencesOutput _referencesOutput;

        out::CvOutput _cvOutput;

        // created on the first frame if async output is on and fits in
        // memory; null otherwise. Declared last so it is destroyed first: its
        // destructor waits for queued frames, which still use the writers
        // above.
        std::unique_ptr<utilities::SerialWorker> _frameWriter;
        bool                                     _frameWriterChecked = false;

        static constexpr std::size_t _frameCapacity = 2;

       public:
        explicit EngineOutput(
            const OutputFileSettings &outputFileSettings,
            const ReferenceSettings  &referenceSettings,
            const UnitSettings       &unitSettings
        );

        void writeEnergyFile(
            size_t step,
            const physicalData::PhysicalData &,
            const Settings &
        );
        void writeInstantEnergyFile(
            size_t step,
            const physicalData::PhysicalData &,
            const Settings &
        );

        void writeXyzFile(const out::Frame &, size_t);
        void writeHybridCenterXyzFile(
            const configurator::HybridConfigurator &,
            size_t
        );
        void writeVelFile(const out::Frame &, size_t);
        void writeForceFile(const out::Frame &, size_t);
        void writeChargeFile(const out::Frame &, size_t);
        void writeRstFile(const out::Frame &, size_t, const Time &finalTime);
        void writeFrame(
            const molsys::SimulationBox &,
            const thermostat::Thermostat &,
            size_t                     step,
            const EnergyPerMol        &potentialEnergy,
            const std::optional<Time> &finalTime
        );
        void waitForFrames();

        [[nodiscard]] static bool asyncOutputFits(
            std::size_t                nAtoms,
            std::optional<std::size_t> availableMemory
        );
        void writeOptRstFile(molsys::SimulationBox &, size_t);

        void writeMomentumFile(size_t step, const physicalData::PhysicalData &);
        void writeVirialFile(size_t, const physicalData::PhysicalData &);
        void writeStressFile(size_t, const physicalData::PhysicalData &);
        void writeBoxFile(size_t, const molsys::Box &);
        void writeOptFile(size_t, const opt::Optimizer &);

        void writeRingPolymerRstFile(std::vector<molsys::SimulationBox> &);
        void writeRingPolymerXyzFile(
            std::vector<molsys::SimulationBox> &,
            size_t
        );
        void writeRingPolymerVelFile(
            std::vector<molsys::SimulationBox> &,
            size_t
        );
        void writeRingPolymerForceFile(
            std::vector<molsys::SimulationBox> &,
            size_t
        );
        void writeRingPolymerChargeFile(
            std::vector<molsys::SimulationBox> &,
            size_t
        );
        void writeRingPolymerEnergyFile(
            size_t,
            const std::vector<physicalData::PhysicalData> &
        );

        void writeCvFile(
            size_t                 step,
            const Time            &simulationTime,
            const cv::BiasManager &biasManager
        );

        void writeTimingsFile();
        void writeReferencesFile();

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] out::EnergyOutput          &getEnergyOutput();
        [[nodiscard]] out::EnergyOutput          &getInstantEnergyOutput();
        [[nodiscard]] out::TrajOutput            &getTrajOutput();
        [[nodiscard]] out::PlainTrajectoryOutput &getXyzHybridCenterOutput();
        [[nodiscard]] out::RstFileOutput         &getRstFileOutput();
        [[nodiscard]] out::InfoOutput            &getInfoOutput();

        [[nodiscard]] out::LogOutput    &getLogOutput();
        [[nodiscard]] out::StdoutOutput &getStdoutOutput();

        [[nodiscard]] out::MomentumOutput &getMomentumOutput();
        [[nodiscard]] out::VirialOutput   &getVirialOutput();
        [[nodiscard]] out::StressOutput   &getStressOutput();
        [[nodiscard]] out::BoxFileOutput  &getBoxFileOutput();

        [[nodiscard]] out::OptOutput &getOptOutput();

        [[nodiscard]]
        out::RingPolymerRestartFileOutput &getRingPolymerRstFileOutput();
        [[nodiscard]]
        out::RingPolymerTrajectoryOutput &getRingPolymerXyzOutput();
        [[nodiscard]]
        out::RingPolymerTrajectoryOutput &getRingPolymerVelOutput();
        [[nodiscard]]
        out::RingPolymerTrajectoryOutput &getRingPolymerForceOutput();
        [[nodiscard]]
        out::RingPolymerTrajectoryOutput &getRingPolymerChargeOutput();
        [[nodiscard]]
        out::RingPolymerEnergyOutput &getRingPolymerEnergyOutput();

        [[nodiscard]] out::TimingsOutput &getTimingsOutput();

       private:
        void _startFrameWriter(std::size_t nAtoms);
        void _writeFrame(
            const out::Frame          &frame,
            size_t                     step,
            bool                       metadata,
            const std::optional<Time> &finalTime
        );
    };

}   // namespace engine

#endif   // ENGINE__ENGINE_OUTPUT_HPP
