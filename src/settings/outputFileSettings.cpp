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

#include "outputFileSettings.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <mstd/file/file.hpp>
#include <string>

#include "exceptions.hpp"
#include "fileExtensions.hpp"
#include "fileInfo.hpp"
#include "generalSettings.hpp"

OutputFileSettings::OutputFileSettings()
{
    _register(EnergyFile);
    _register(InstEnFile);
    _register(RestartFile);
    _register(MomentumFile);
    _register(PositionFile);
    _register(HybridCenterFile);
    _register(VelocityFile);
    _register(ForceFile);
    _register(ChargeFile);
    _register(LogFile);
    _register(ReferenceFile);
    _register(InfoFile);
    _register(VirialFile);
    _register(StressFile);
    _register(BoxFile);
    _register(OptimizationFile);
    _register(RpmdRestartFile);
    _register(RpmdPositionFile);
    _register(RpmdVelocityFile);
    _register(RpmdForceFile);
    _register(RpmdChargeFile);
    _register(RpmdEnergyFile);
    _register(TimingsFile);
    _register(HessianFile);
    _register(HessianInfoFile);
    _register(ExtXYZFile);
    _register(H5MDFile);
    _register(ASEFile);
    _register(ZarrFile);
    _register(CvFile);
}

/**
 * @brief registers a file with the file manager
 *
 * @param fileInfo the information about the file to be registered
 */
void OutputFileSettings::_register(const FileInfo& fileInfo)
{
    if (_fileSettings.contains(fileInfo))
        throw exc::InternalException("File info already registered");

    _fileSettings.emplace(
        fileInfo,
        Setting<mstd::File, "Output File">{mstd::File{
            DefaultFiles::getDefaultFileName(fileInfo),
            getFileType(fileInfo)
        }}
    );
}

/**
 * @brief finalizes the output file settings by determining the file prefix
 *        and replacing default file names with the appropriate prefixed
 *        names; afterwards it checks that no file this run writes exists
 *        already, unless overwriting is enabled
 *
 * @param generalSettings the general settings of the current run, used to
 * determine which files are required
 * @param optimizeBeforeHessian whether a hessian run optimizes first
 *
 * @throw exc::InputFileException if a required file exists and output files
 * must not be overwritten
 */
void OutputFileSettings::finalize(
    const GeneralSettings& generalSettings,
    bool                   optimizeBeforeHessian
)
{
    std::string prefix;

    if (0 == _outputFrequency.get())
        _outputFrequency.setBySystem(UINT64_MAX);

    if (!_filePrefix.isSetByUser())
        prefix = _determineMostCommonPrefix();
    else
        prefix = _filePrefix.get();

    _replaceDefaultValues(prefix);

    _throwIfRequiredFileExists(generalSettings, optimizeBeforeHessian);
}

/**
 * @brief the output files a run of the given job type writes
 *
 * @details the one place that decides whether a file is needed: the
 * position and force files for every job, the velocity and charge files
 * for MD with plain xyz output, one extxyz, H5MD, ASE or Zarr file instead
 * of these four for other MD trajectory formats, and the files of the
 * hybrid, ring polymer and optimization variants
 *
 * @param generalSettings the general settings of the current run, used to
 * determine which files are required
 * @param optimizeBeforeHessian whether a hessian run optimizes first
 *
 * @return the file infos, each of which has a registered file name
 */
std::vector<FileInfo> OutputFileSettings::_getRequiredFiles(
    const GeneralSettings& generalSettings,
    bool                   optimizeBeforeHessian
) const
{
    std::vector<FileInfo> files = {
        LogFile,
        TimingsFile,
        RestartFile,
        EnergyFile,
        InfoFile,
    };

    const auto& jobType = generalSettings.get_jobType();

    const auto isMD   = isMDJobType(jobType);
    const auto format = _trajFormat.get();

    if (!isMD || format == TrajectoryFormat::XYZ)
    {
        files.emplace_back(PositionFile);
        files.emplace_back(ForceFile);
    }

    if (isOptJobType(jobType) ||
        (jobType == JobType::MM_HESSIAN && optimizeBeforeHessian))
    {
        files.emplace_back(OptimizationFile);
    }

    if (!isMD)
    {
        return files;
    }

    files.insert(
        files.end(),
        {InstEnFile, MomentumFile, VirialFile, StressFile, BoxFile}
    );

    switch (format)
    {
        case TrajectoryFormat::XYZ:
            files.emplace_back(VelocityFile);
            files.emplace_back(ChargeFile);
            break;
        case TrajectoryFormat::EXTXYZ: files.emplace_back(ExtXYZFile); break;
        case TrajectoryFormat::H5MD: files.emplace_back(H5MDFile); break;
        case TrajectoryFormat::ASE: files.emplace_back(ASEFile); break;
        case TrajectoryFormat::ZARR: files.emplace_back(ZarrFile); break;
    }

    if (isHybridJobType(jobType))
    {
        files.emplace_back(HybridCenterFile);
    }

    if (isRingPolymerMDActivated(jobType))
    {
        files.insert(
            files.end(),
            {RpmdRestartFile,
             RpmdPositionFile,
             RpmdVelocityFile,
             RpmdForceFile,
             RpmdChargeFile,
             RpmdEnergyFile}
        );
    }

    if (generalSettings.get_cvsActivated())
    {
        files.emplace_back(CvFile);
    }

    return files;
}

/**
 * @brief checks that the files of the run do not exist yet
 *
 * @param generalSettings the general settings of the current run, used to
 * determine which files are required
 * @param optimizeBeforeHessian
 *
 * @throw exc::InputFileException if a required file exists and output files
 * must not be overwritten
 */
void OutputFileSettings::_throwIfRequiredFileExists(
    const GeneralSettings& generalSettings,
    bool                   optimizeBeforeHessian
) const
{
    if (_overwriteOutputFiles.get())
    {
        return;
    }

    for (const auto& fileInfo :
         _getRequiredFiles(generalSettings, optimizeBeforeHessian))
    {
        const auto fileName = getFileName(fileInfo);

        if (std::filesystem::exists(fileName))
        {
            throw exc::InputFileException(
                "File already exists - file name = " + fileName
            );
        }
    }
}

/**
 * @brief replaces the default restart file name
 *
 * @param prefix
 */
void OutputFileSettings::_replaceDefaultValues(const std::string& prefix)
{
    for (auto& setting : _fileSettings)
    {
        if (!setting.second.isSetByUser())
        {
            const auto& extension = DefaultFiles::getExtension(setting.first);
            setting.second.setBySystem(
                mstd::File{prefix + extension, getFileType(setting.first)}
            );
        }
    }
}

/**
 * @brief determines the most common prefix of all output files
 *
 * @return most common prefix
 */
std::string OutputFileSettings::_determineMostCommonPrefix() const
{
    std::vector<std::string> fileNames;
    auto                     removeEnding = [&fileNames](const auto& pair)
    {
        auto       name = pair.second.get().fileName();
        const auto pos  = name.find_first_of('.');
        if (pos != std::string::npos)
            name.erase(pos);
        fileNames.push_back(name);
    };

    std::ranges::for_each(_fileSettings, removeEnding);

    auto uniqueFileNames = fileNames;

    std::ranges::sort(uniqueFileNames);
    const auto [first, last] = std::ranges::unique(uniqueFileNames);
    uniqueFileNames.erase(first, last);

    std::string mostCommonPrefix = DefaultFiles::prefix;
    auto        count            = 0;

    auto getHighestOccurrence =
        [&fileNames, &mostCommonPrefix, &count](const std::string& fileName)
    {
        if (fileName == DefaultFiles::prefix)
            return;

        const auto occurrence = std::ranges::count(fileNames, fileName);

        if (occurrence > count)
        {
            mostCommonPrefix = fileName;
            count            = static_cast<int>(occurrence);
        }
    };

    std::ranges::for_each(uniqueFileNames, getHighestOccurrence);

    return mostCommonPrefix;
}

/**
 * @brief sets the file name
 *
 * @param name
 * @param fileInfo
 */
void OutputFileSettings::setFileNameByUser(
    const std::string& name,
    const FileInfo&    fileInfo
)
{
    if (!_fileSettings.contains(fileInfo))
        throw exc::InternalException("File info not registered");

    _fileSettings.at(fileInfo).setByUser(
        mstd::File{name, getFileType(fileInfo)}
    );
}

/**
 * @brief get the file name corresponding to the given FileInfo
 *
 * @param fileInfo
 * @return std::string
 */
std::string OutputFileSettings::getFileName(const FileInfo& fileInfo) const
{
    if (!_fileSettings.contains(fileInfo))
        throw exc::InternalException("File info not registered");

    return _fileSettings.at(fileInfo).get().fileName();
}
