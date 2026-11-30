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
#include "inputKeyAdapter.hpp"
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
         * @param parser The input file parser
         * @param registry The key registry
         * @param isRequired Flag indicating whether the key is required
         * paths
         *
         */
        void addFileKeyword(
            const KeyMetadata  &metaData,
            const FileInfo     &fileInfo,
            auto               &parser,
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

            parser.addKeyword(
                metaData.name,
                adapt(registry.registerKey(keyRegistry())),
                false
            );
        }
    }   // namespace

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define ADD_FILE_KEYWORD(metaData, fileInfo) \
    addFileKeyword(                          \
        metaData,                            \
        fileInfo,                            \
        *this,                               \
        _getRegistry(),                      \
        *_outputFileSettings                 \
    )

    /**
     * @brief Construct a new Input File Parser Output:: Input File Parser
     * Output object
     *
     * @details following keywords are added to the _keywordFuncMap,
     * _keywordRequiredMap and _keywordCountMap:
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

        addLogFilenameKeyword();
        addReferenceFilenameKeyword();
        addInfoFilenameKeyword();
        addEnergyFilenameKeyword();
        addInstantEnergyFilenameKeyword();
        addTrajectoryFilenameKeyword();
        addHybridCenterFilenameKeyword();
        addVelocityFilenameKeyword();
        addForceFilenameKeyword();
        addRestartFilenameKeyword();
        addChargeFilenameKeyword();
        addExtxyzFilenameKeyword();
        addH5mdFilenameKeyword();
        addAseTrajFilenameKeyword();
        addZarrTrajFilenameKeyword();
        addMomentumFilenameKeyword();
        addVirialFilenameKeyword();
        addStressFilenameKeyword();
        addBoxFilenameKeyword();
        addTimingsFilenameKeyword();
        addOptFilenameKeyword();

        addRPMDRestartFilenameKeyword();
        addRPMDTrajectoryFilenameKeyword();
        addRPMDVelocityFilenameKeyword();
        addRPMDForceFilenameKeyword();
        addRPMDChargeFilenameKeyword();
        addRPMDEnergyFilenameKeyword();

        addHessianFileKeyword();
        addHessianInfoFileKeyword();

        addOverwriteOutputKeyword();
        addIncludeOutputMetadataKeyword();
        addAsyncOutputKeyword();
        addTrajectoryFormatKeyword();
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = false,
                .onSet        = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = false,
                .onSet        = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = true,
                .onSet        = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .defaultValue = 1,
                .onSet        = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<std::string>{
                .metadata = metaData,
                .onSet    = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
    }

    /**
     * @brief add reference filename keyword to the input parser
     *
     * @details this keyword controls the filename for the reference output
     */
    void OutputInputParser::addLogFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "output_file",
            .title       = "Log filename",
            .description = "Filename for the log output"
        };

        ADD_FILE_KEYWORD(metaData, LogFile);
    }

    /**
     * @brief add reference filename keyword to the input parser
     *
     * @details this keyword controls the filename for the reference output
     */
    void OutputInputParser::addReferenceFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "reference_file",
            .title       = "Reference filename",
            .description = "Filename for the reference output"
        };

        ADD_FILE_KEYWORD(metaData, ReferenceFile);
    }

    /**
     * @brief add info filename keyword to the input parser
     *
     * @details this keyword controls the filename for the info output
     */
    void OutputInputParser::addInfoFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "info_file",
            .title       = "Info filename",
            .description = "Filename for the info output"
        };

        ADD_FILE_KEYWORD(metaData, InfoFile);
    }

    /**
     * @brief add energy filename keyword to the input parser
     *
     * @details this keyword controls the filename for the energy output
     */
    void OutputInputParser::addEnergyFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "energy_file",
            .title       = "Energy filename",
            .description = "Filename for the energy output"
        };

        ADD_FILE_KEYWORD(metaData, EnergyFile);
    }

    /**
     * @brief add instant energy filename keyword to the input parser
     *
     * @details this keyword controls the filename for the instant energy output
     */
    void OutputInputParser::addInstantEnergyFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "instant_energy_file",
            .title       = "Instant Energy filename",
            .description = "Filename for the instant energy output"
        };

        ADD_FILE_KEYWORD(metaData, InstEnFile);
    }

    /**
     * @brief add trajectory filename keyword to the input parser
     *
     * @details this keyword controls the filename for the trajectory output
     */
    void OutputInputParser::addTrajectoryFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "traj_file",
            .title       = "Trajectory filename",
            .description = "Filename for the trajectory output"
        };

        ADD_FILE_KEYWORD(metaData, PositionFile);
    }

    /**
     * @brief add hybrid center filename keyword to the input parser
     *
     * @details this keyword controls the filename for the hybrid center output
     */
    void OutputInputParser::addHybridCenterFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hybrid_center_file",
            .title       = "Hybrid Center filename",
            .description = "Filename for the hybrid center output"
        };

        ADD_FILE_KEYWORD(metaData, HybridCenterFile);
    }

    /**
     * @brief add velocity filename keyword to the input parser
     *
     * @details this keyword controls the filename for the velocity output
     */
    void OutputInputParser::addVelocityFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "vel_file",
            .title       = "Velocity filename",
            .description = "Filename for the velocity output"
        };

        ADD_FILE_KEYWORD(metaData, VelocityFile);
    }

    /**
     * @brief add force filename keyword to the input parser
     *
     * @details this keyword controls the filename for the force output
     */
    void OutputInputParser::addForceFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "force_file",
            .title       = "Force filename",
            .description = "Filename for the force output"
        };

        ADD_FILE_KEYWORD(metaData, ForceFile);
    }

    /**
     * @brief add restart filename keyword to the input parser
     *
     * @details this keyword controls the filename for the restart output
     */
    void OutputInputParser::addRestartFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "restart_file",
            .title       = "Restart filename",
            .description = "Filename for the restart output"
        };

        ADD_FILE_KEYWORD(metaData, RestartFile);
    }

    /**
     * @brief add charge filename keyword to the input parser
     *
     * @details this keyword controls the filename for the charge output
     */
    void OutputInputParser::addChargeFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "charge_file",
            .title       = "Charge filename",
            .description = "Filename for the charge output"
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

        auto &key = _getRegistry().registerKey(
            KeyRegistry<TrajectoryFormat>{
                .metadata     = metaData,
                .defaultValue = TrajectoryFormat::XYZ,
                .onSet        = setValue,
            }
        );

        addKeyword(metaData.name, adapt(key), false);
    }

    /**
     * @brief add extxyz filename keyword to the input parser
     *
     * @details the H5MD file is only written if traj_format = h5md
     */
    void OutputInputParser::addExtxyzFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "extxyz_file",
            .title = "Extended xyz filename",
            .description =
                "Filename for the extended xyz trajectory, written if "
                "traj_format = extxyz"
        };

        ADD_FILE_KEYWORD(metaData, ExtXYZFile);
    }

    /**
     * @brief add h5md filename keyword to the input parser
     *
     * @details the H5MD file is only written if traj_format = h5md
     */
    void OutputInputParser::addH5mdFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "h5md_file",
            .title = "H5MD filename",
            .description =
                "Filename for the H5MD trajectory, written if "
                "traj_format = h5md"
        };

        ADD_FILE_KEYWORD(metaData, H5MDFile);
    }

    /**
     * @brief add ASE trajectory filename keyword to the input parser
     *
     * @details the ASE trajectory is only written if traj_format = ase
     */
    void OutputInputParser::addAseTrajFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "ase_traj_file",
            .title = "ASE trajectory filename",
            .description =
                "Filename for the ASE trajectory (.ase.traj), written if "
                "traj_format = ase"
        };

        ADD_FILE_KEYWORD(metaData, ASEFile);
    }

    /**
     * @brief add Zarr trajectory filename keyword to the input parser
     *
     * @details the Zarr store is only written if traj_format = zarr
     */
    void OutputInputParser::addZarrTrajFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "zarr_traj_file",
            .title = "Zarr trajectory filename",
            .description =
                "Directory of the Zarr v3 trajectory store, written if "
                "traj_format = zarr"
        };

        ADD_FILE_KEYWORD(metaData, ZarrFile);
    }

    /**
     * @brief add momentum filename keyword to the input parser
     *
     * @details this keyword controls the filename for the momentum output
     */
    void OutputInputParser::addMomentumFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "momentum_file",
            .title       = "Momentum filename",
            .description = "Filename for the momentum output"
        };

        ADD_FILE_KEYWORD(metaData, MomentumFile);
    }

    /**
     * @brief add stress filename keyword to the input parser
     *
     * @details this keyword controls the filename for the stress output
     */
    void OutputInputParser::addStressFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "stress_file",
            .title       = "Stress filename",
            .description = "Filename for the stress output"
        };

        ADD_FILE_KEYWORD(metaData, StressFile);
    }

    /**
     * @brief add virial filename keyword to the input parser
     *
     * @details this keyword controls the filename for the virial output
     */
    void OutputInputParser::addVirialFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "virial_file",
            .title       = "Virial filename",
            .description = "Filename for the virial output"
        };

        ADD_FILE_KEYWORD(metaData, VirialFile);
    }

    /**
     * @brief add box filename keyword to the input parser
     *
     * @details this keyword controls the filename for the box output
     */
    void OutputInputParser::addBoxFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "box_file",
            .title       = "Box filename",
            .description = "Filename for the box output"
        };

        ADD_FILE_KEYWORD(metaData, BoxFile);
    }

    /**
     * @brief add timings filename keyword to the input parser
     *
     * @details this keyword controls the filename for the timings output
     */
    void OutputInputParser::addTimingsFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "timings_file",
            .title       = "Timings filename",
            .description = "Filename for the timings output"
        };

        ADD_FILE_KEYWORD(metaData, TimingsFile);
    }

    /**
     * @brief add optimization filename keyword to the input parser
     *
     * @details this keyword controls the filename for the optimization output
     */
    void OutputInputParser::addOptFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "opt_file",
            .title       = "Optimization filename",
            .description = "Filename for the optimization output"
        };

        ADD_FILE_KEYWORD(metaData, OptimizationFile);
    }

    /**
     * @brief parse RPMD restart filename of simulation and add it to output
     *
     * @details default value is default.rpmd.rst
     */
    void OutputInputParser::addRPMDRestartFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_restart_file",
            .title       = "RPMD Restart filename",
            .description = "Filename for the RPMD restart output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdRestartFile);
    }

    /**
     * @brief add RPMD trajectory filename keyword to the input parser
     *
     * @details this keyword controls the filename for the RPMD trajectory
     * output
     */
    void OutputInputParser::addRPMDTrajectoryFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_traj_file",
            .title       = "RPMD Trajectory filename",
            .description = "Filename for the RPMD trajectory output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdPositionFile);
    }

    /**
     * @brief add RPMD velocity filename keyword to the input parser
     *
     * @details this keyword controls the filename for the RPMD velocity output
     */
    void OutputInputParser::addRPMDVelocityFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_vel_file",
            .title       = "RPMD Velocity filename",
            .description = "Filename for the RPMD velocity output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdVelocityFile);
    }

    /**
     * @brief add RPMD force filename keyword to the input parser
     *
     * @details this keyword controls the filename for the RPMD force output
     */
    void OutputInputParser::addRPMDForceFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_force_file",
            .title       = "RPMD Force filename",
            .description = "Filename for the RPMD force output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdForceFile);
    }

    /**
     * @brief add RPMD charge filename keyword to the input parser
     *
     * @details this keyword controls the filename for the RPMD charge output
     */
    void OutputInputParser::addRPMDChargeFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_charge_file",
            .title       = "RPMD Charge filename",
            .description = "Filename for the RPMD charge output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdChargeFile);
    }

    /**
     * @brief add RPMD energy filename keyword to the input parser
     *
     * @details this keyword controls the filename for the RPMD energy output
     */
    void OutputInputParser::addRPMDEnergyFilenameKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rpmd_energy_file",
            .title       = "RPMD Energy filename",
            .description = "Filename for the RPMD energy output"
        };

        ADD_FILE_KEYWORD(metaData, RpmdEnergyFile);
    }

    /**
     * @brief add Hessian file keyword to the input parser
     *
     * @details this keyword controls the filename for the Hessian output
     */
    void OutputInputParser::addHessianFileKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hessian_file",
            .title       = "Hessian filename",
            .description = "Filename for the Hessian output"
        };

        ADD_FILE_KEYWORD(metaData, HessianFile);
    }

    /**
     * @brief add Hessian info file keyword to the input parser
     *
     * @details this keyword controls the filename for the Hessian info output
     */
    void OutputInputParser::addHessianInfoFileKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "hessian_info_file",
            .title       = "Hessian info filename",
            .description = "Filename for the Hessian info output"
        };

        ADD_FILE_KEYWORD(metaData, HessianInfoFile);
    }
#undef ADD_FILE_KEYWORD

}   // namespace input
