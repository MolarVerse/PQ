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

#include "outputInputParser.hpp"

#include <cstddef>

#include "fileInfo.hpp"
#include "inputRegistry.hpp"
#include "keyMetaData.hpp"
#include "keyRegistry.hpp"
#include "outputFileSettings.hpp"

namespace input
{
    namespace
    {
        /**
         * @brief Add a file keyword to the parser
         *
         * @param metaData The metadata for the key
         * @param setValue The function to set the value
         * @param registry The key registry
         * @param outputFileSettings The output file settings
         *
         */
        void addFileKeyword(
            const KeyMetadata  &metaData,
            const FileInfo     &fileInfo,
            auto               &registry,
            OutputFileSettings &outputFileSettings
        )
        {
            // fileInfo is captured by value: callers pass the concrete info
            // structs, which are converted to a temporary FileInfo, so a
            // reference would dangle once this function returns
            const auto setValue =
                [&outputFileSettings, fileInfo](const std::string &value)
            { outputFileSettings.setFileNameByUser(value, fileInfo); };

            auto keyRegistry = [&, metaData, setValue]()
            {
                return KeyRegistry<std::string>{
                    .metadata = metaData,
                    .onSet    = setValue
                };
            };

            registry.registerKey(keyRegistry());
        }
    }   // namespace

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define ADD_FILE_KEYWORD(metaData, fileInfo) \
    addFileKeyword(metaData, fileInfo, getRegistry(), *_outputFileSettings)

    /**
     * @brief Construct a new Input File Parser Output:: Input File Parser
     * Output object
     *
     * @details following keywords are registered:
     * 1)  output_freq "<size_t>"
     * 2)  file_prefix "<string>"
     * 3)  output_file "<string>"
     * 4)  ref_file "<string>"
     * 5)  info_file "<string>"
     * 6)  energy_file "<string>"
     * 7)  instant_energy_file "<string>"
     * 8)  traj_file "<string>"
     * 9)  vel_file "<string>"
     * 10) force_file "<string>"
     * 11) restart_file "<string>"
     * 12) charge_file "<string>"
     * 13) momentum_file "<string>"
     * 14) virial_file "<string>"
     * 15) stress_file "<string>"
     * 16) box_file "<string>"
     * 17) timings_file "<string>"
     * 18) opt_file "<string>"
     * 19) rpmd_restart_file "<string>"
     * 20) rpmd_traj_file "<string>"
     * 21) rpmd_vel_file "<string>"
     * 22) rpmd_force_file "<string>"
     * 23) rpmd_charge_file "<string>"
     * 24) rpmd_energy_file "<string>"
     * 25) include_output_metadata "<bool>"
     */
    OutputInputParser::OutputInputParser(OutputFileSettings &outputFileSettings)
        : _outputFileSettings(outputFileSettings)
    {
        addOutputFrequencyKeyword();
        addFilePrefixKeyword();

        addLogFileNameKeyword();
        addReferenceFileNameKeyword();
        addInfoFileNameKeyword();
        addEnergyFileNameKeyword();
        addInstantEnergyFileNameKeyword();
        addTrajectoryFileNameKeyword();
        addHybridCenterFileNameKeyword();
        addVelocityFileNameKeyword();
        addForceFileNameKeyword();
        addRestartFileNameKeyword();
        addChargeFileNameKeyword();
        addExtxyzFileNameKeyword();
        addH5mdFileNameKeyword();
        addAseTrajFileNameKeyword();
        addZarrTrajFileNameKeyword();
        addMomentumFileNameKeyword();
        addVirialFileNameKeyword();
        addStressFileNameKeyword();
        addBoxFileNameKeyword();
        addTimingsFileNameKeyword();
        addOptFileNameKeyword();

        addRPMDRestartFileNameKeyword();
        addRPMDTrajectoryFileNameKeyword();
        addRPMDVelocityFileNameKeyword();
        addRPMDForceFileNameKeyword();
        addRPMDChargeFileNameKeyword();
        addRPMDEnergyFileNameKeyword();

        addHessianFileKeyword();
        addHessianInfoFileKeyword();

        addOverwriteOutputKeyword();
        addIncludeOutputMetadataKeyword();
        addAsyncOutputKeyword();
        addTrajectoryFormatKeyword();
        addCVFileNameKeyword();
    }

    /**
     * @brief add overwrite output keyword to the input parser
     *
     * @details this keyword controls whether existing output files should be
     * overwritten
     */
    void OutputInputParser::addOverwriteOutputKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "overwrite_output",
            .title       = "Overwrite output files",
            .description = "Whether to overwrite existing output files"
        };

        const auto setValue = [this](bool value)
        { _outputFileSettings->set_overwriteOutputFilesByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = false,
                .onSet        = setValue,
            }
        );
    }

    /**
     * @brief add include output metadata keyword to the input parser
     *
     * @details this keyword controls whether metadata should be included in
     * output files
     */
    void OutputInputParser::addIncludeOutputMetadataKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "include_output_metadata",
            .title       = "Include output metadata",
            .description = "Whether to include metadata in output files"
        };

        const auto setValue = [this](bool value)
        { _outputFileSettings->set_includeOutputMetadataByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = false,
                .onSet        = setValue,
            }
        );
    }

    /**
     * @brief add async output keyword to the input parser
     *
     * @details this keyword controls whether MD trajectory and restart files
     * are written on a separate thread
     */
    void OutputInputParser::addAsyncOutputKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "async_output",
            .title = "Asynchronous output",
            .description =
                "Whether MD trajectory and restart files are "
                "written on a separate thread"
        };

        const auto setValue = [this](bool value)
        { _outputFileSettings->set_asyncOutputByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = true,
                .onSet        = setValue,
            }
        );
    }

    /**
     * @brief add output frequency keyword to the input parser
     *
     * @details this keyword controls the frequency at which output files are
     * generated
     */
    void OutputInputParser::addOutputFrequencyKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "output_freq",
            .title       = "Output frequency",
            .description = "Frequency at which output files are generated"
        };

        const auto setValue = [this](size_t value)
        { _outputFileSettings->set_outputFrequencyByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .defaultValue = 1,
                .onSet        = setValue,
            }
        );
    }

    /**
     * @brief add file prefix keyword to the input parser
     *
     * @details this keyword controls the prefix for output files
     */
    void OutputInputParser::addFilePrefixKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "file_prefix",
            .title       = "File prefix",
            .description = "Prefix for output files"
        };

        const auto setValue = [this](const std::string &value)
        { _outputFileSettings->set_filePrefixByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );
    }

    /**
     * @brief add reference fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the reference output
     */
    void OutputInputParser::addLogFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "output_file",
            .title       = "Log file name",
            .description = "File name for the log output"
        };

        ADD_FILE_KEYWORD(metaData, LogFile);
    }

    /**
     * @brief add reference fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the reference output
     */
    void OutputInputParser::addReferenceFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "reference_file",
            .title       = "Reference file name",
            .description = "File name for the reference output"
        };

        ADD_FILE_KEYWORD(metaData, ReferenceFile);
    }

    /**
     * @brief add info fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the info output
     */
    void OutputInputParser::addInfoFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "info_file",
            .title       = "Info file name",
            .description = "File name for the info output"
        };

        ADD_FILE_KEYWORD(metaData, InfoFile);
    }

    /**
     * @brief add energy fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the energy output
     */
    void OutputInputParser::addEnergyFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "energy_file",
            .title       = "Energy file name",
            .description = "File name for the energy output"
        };

        ADD_FILE_KEYWORD(metaData, EnergyFile);
    }

    /**
     * @brief add instant energy fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the instant energy output
     */
    void OutputInputParser::addInstantEnergyFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "instant_energy_file",
            .title       = "Instant Energy file name",
            .description = "File name for the instant energy output"
        };

        ADD_FILE_KEYWORD(metaData, InstEnFile);
    }

    /**
     * @brief add trajectory fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the trajectory output
     */
    void OutputInputParser::addTrajectoryFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "traj_file",
            .title       = "Trajectory file name",
            .description = "File name for the trajectory output"
        };

        ADD_FILE_KEYWORD(metaData, PositionFile);
    }

    /**
     * @brief add hybrid center fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the hybrid center output
     */
    void OutputInputParser::addHybridCenterFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hybrid_center_file",
            .title       = "Hybrid Center file name",
            .description = "File name for the hybrid center output"
        };

        ADD_FILE_KEYWORD(metaData, HybridCenterFile);
    }

    /**
     * @brief add velocity fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the velocity output
     */
    void OutputInputParser::addVelocityFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "vel_file",
            .title       = "Velocity file name",
            .description = "File name for the velocity output"
        };

        ADD_FILE_KEYWORD(metaData, VelocityFile);
    }

    /**
     * @brief add force fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the force output
     */
    void OutputInputParser::addForceFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "force_file",
            .title       = "Force file name",
            .description = "File name for the force output"
        };

        ADD_FILE_KEYWORD(metaData, ForceFile);
    }

    /**
     * @brief add restart fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the restart output
     */
    void OutputInputParser::addRestartFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "restart_file",
            .title       = "Restart file name",
            .description = "File name for the restart output"
        };

        ADD_FILE_KEYWORD(metaData, RestartFile);
    }

    /**
     * @brief add charge fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the charge output
     */
    void OutputInputParser::addChargeFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "charge_file",
            .title       = "Charge file name",
            .description = "File name for the charge output"
        };

        ADD_FILE_KEYWORD(metaData, ChargeFile);
    }

    /**
     * @brief add trajectory format keyword to the input parser
     *
     * @details extxyz writes one extxyz file instead of the xyz, velocity,
     * force and charge files
     */
    void OutputInputParser::addTrajectoryFormatKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "traj_format",
            .title = "Trajectory format",
            .description =
                "File format of the MD trajectory: xyz (separate xyz, vel, "
                "force and chrg files), extxyz (one extended xyz file in PQ "
                "units), h5md (one H5MD/HDF5 file in PQ units), ase (one "
                "ASE .traj file in ASE units) or zarr (one Zarr v3 store in "
                "PQ units)"
        };

        const auto setValue = [this](TrajectoryFormat value)
        { _outputFileSettings->set_trajFormatByUser(value); };

        getRegistry().registerKey(
            KeyRegistry<TrajectoryFormat>{
                .metadata     = metaData,
                .defaultValue = TrajectoryFormat::XYZ,
                .onSet        = setValue,
            }
        );
    }

    /**
     * @brief add extxyz fileName keyword to the input parser
     *
     * @details the H5MD file is only written if traj_format = h5md
     */
    void OutputInputParser::addExtxyzFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "extxyz_file",
            .title = "Extended xyz file name",
            .description =
                "File name for the extended xyz trajectory, written if "
                "traj_format = extxyz"
        };

        ADD_FILE_KEYWORD(metaData, ExtXYZFile);
    }

    /**
     * @brief add h5md fileName keyword to the input parser
     *
     * @details the H5MD file is only written if traj_format = h5md
     */
    void OutputInputParser::addH5mdFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "h5md_file",
            .title = "H5MD file name",
            .description =
                "File name for the H5MD trajectory, written if "
                "traj_format = h5md"
        };

        ADD_FILE_KEYWORD(metaData, H5MDFile);
    }

    /**
     * @brief add ASE trajectory fileName keyword to the input parser
     *
     * @details the ASE trajectory is only written if traj_format = ase
     */
    void OutputInputParser::addAseTrajFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "ase_traj_file",
            .title = "ASE trajectory file name",
            .description =
                "File name for the ASE trajectory (.ase.traj), written if "
                "traj_format = ase"
        };

        ADD_FILE_KEYWORD(metaData, ASEFile);
    }

    /**
     * @brief add Zarr trajectory file name keyword to the input parser
     *
     * @details the Zarr store is only written if traj_format = zarr
     */
    void OutputInputParser::addZarrTrajFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "zarr_traj_file",
            .title = "Zarr trajectory file name",
            .description =
                "Directory of the Zarr v3 trajectory store, written if "
                "traj_format = zarr"
        };

        ADD_FILE_KEYWORD(metaData, ZarrFile);
    }

    /**
     * @brief add momentum fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the momentum output
     */
    void OutputInputParser::addMomentumFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "momentum_file",
            .title       = "Momentum file name",
            .description = "File name for the momentum output"
        };

        ADD_FILE_KEYWORD(metaData, MomentumFile);
    }

    /**
     * @brief add stress fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the stress output
     */
    void OutputInputParser::addStressFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "stress_file",
            .title       = "Stress file name",
            .description = "File name for the stress output"
        };

        ADD_FILE_KEYWORD(metaData, StressFile);
    }

    /**
     * @brief add virial fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the virial output
     */
    void OutputInputParser::addVirialFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "virial_file",
            .title       = "Virial file name",
            .description = "File name for the virial output"
        };

        ADD_FILE_KEYWORD(metaData, VirialFile);
    }

    /**
     * @brief add box fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the box output
     */
    void OutputInputParser::addBoxFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "box_file",
            .title       = "Box file name",
            .description = "File name for the box output"
        };

        ADD_FILE_KEYWORD(metaData, BoxFile);
    }

    /**
     * @brief add timings fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the timings output
     */
    void OutputInputParser::addTimingsFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "timings_file",
            .title       = "Timings file name",
            .description = "File name for the timings output"
        };

        ADD_FILE_KEYWORD(metaData, TimingsFile);
    }

    /**
     * @brief add optimization fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the optimization output
     */
    void OutputInputParser::addOptFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "opt_file",
            .title       = "Optimization file name",
            .description = "File name for the optimization output"
        };

        ADD_FILE_KEYWORD(metaData, OptimizationFile);
    }

    /**
     * @brief parse RPMD restart fileName of simulation and add it to output
     *
     * @details default value is default.rpmd.rst
     */
    void OutputInputParser::addRPMDRestartFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_restart_file",
            .title       = "RPMD Restart file name",
            .description = "File name for the RPMD restart output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdRestartFile);
    }

    /**
     * @brief add RPMD trajectory fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the RPMD trajectory
     * output
     */
    void OutputInputParser::addRPMDTrajectoryFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_traj_file",
            .title       = "RPMD Trajectory file name",
            .description = "File name for the RPMD trajectory output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdPositionFile);
    }

    /**
     * @brief add RPMD velocity fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the RPMD velocity output
     */
    void OutputInputParser::addRPMDVelocityFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_vel_file",
            .title       = "RPMD Velocity file name",
            .description = "File name for the RPMD velocity output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdVelocityFile);
    }

    /**
     * @brief add RPMD force fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the RPMD force output
     */
    void OutputInputParser::addRPMDForceFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_force_file",
            .title       = "RPMD Force file name",
            .description = "File name for the RPMD force output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdForceFile);
    }

    /**
     * @brief add RPMD charge fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the RPMD charge output
     */
    void OutputInputParser::addRPMDChargeFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_charge_file",
            .title       = "RPMD Charge file name",
            .description = "File name for the RPMD charge output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdChargeFile);
    }

    /**
     * @brief add RPMD energy fileName keyword to the input parser
     *
     * @details this keyword controls the fileName for the RPMD energy output
     */
    void OutputInputParser::addRPMDEnergyFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_energy_file",
            .title       = "RPMD Energy file name",
            .description = "File name for the RPMD energy output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdEnergyFile);
    }

    /**
     * @brief add Hessian file keyword to the input parser
     *
     * @details this keyword controls the fileName for the Hessian output
     */
    void OutputInputParser::addHessianFileKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hessian_file",
            .title       = "Hessian file name",
            .description = "File name for the Hessian output"
        };

        ADD_FILE_KEYWORD(metaData, HessianFile);
    }

    /**
     * @brief add Hessian info file keyword to the input parser
     *
     * @details this keyword controls the fileName for the Hessian info output
     */
    void OutputInputParser::addHessianInfoFileKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hessian_info_file",
            .title       = "Hessian info file name",
            .description = "File name for the Hessian info output"
        };

        ADD_FILE_KEYWORD(metaData, HessianInfoFile);
    }

    /**
     * @brief add CV file keyword to the input parser
     *
     * @details this keyword controls the fileName for the CV output
     */
    void OutputInputParser::addCVFileNameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "enhanced-sampling-output",
            .title       = "Enhanced Sampling Output file name",
            .description = "File name for the enhanced sampling output"
        };

        ADD_FILE_KEYWORD(metaData, CvFile);
    }
#undef ADD_FILE_KEYWORD

}   // namespace input
