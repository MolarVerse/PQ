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

#ifndef SETTINGS__OUTPUT_FILE_SETTINGS_HPP
#define SETTINGS__OUTPUT_FILE_SETTINGS_HPP

#include <cstddef>
#include <map>
#include <mstd/file.hpp>
#include <string>
#include <vector>

#include "enums/file.hpp"
#include "fileInfo.hpp"
#include "setting.hpp"

struct TestOutputFileSettings;
class GeneralSettings;

/**
 * @class OutputFileSettings
 *
 * @brief class to store settings of the output files
 *
 */
class OutputFileSettings
{
   private:
    std::map<FileInfo, Setting<mstd::File, "Output File">> _fileSettings;

    Setting<size_t, "Output Frequency"> _outputFrequency{1};

    Setting<bool, "Overwrite Output Files">  _overwriteOutputFiles{false};
    Setting<bool, "Include Output Metadata"> _includeOutputMetadata{false};
    Setting<bool, "Async Output">            _asyncOutput{true};
    Setting<TrajectoryFormat, "Trajectory Format"> _trajFormat{
        TrajectoryFormat::XYZ
    };
    Setting<std::string, "File Prefix"> _filePrefix;

   public:
    OutputFileSettings();
    void finalize(
        const GeneralSettings &generalSettings,
        bool                   optimizeBeforeHessian
    );

    SETTING_GETTER_AND_SETTER_BY_USER(_outputFrequency);
    SETTING_GETTER_AND_SETTER_BY_USER(_overwriteOutputFiles);
    SETTING_GETTER_AND_SETTER_BY_USER(_includeOutputMetadata);
    SETTING_GETTER_AND_SETTER_BY_USER(_asyncOutput);
    SETTING_GETTER_AND_SETTER_BY_USER(_trajFormat);
    SETTING_GETTER_AND_SETTER_BY_USER(_filePrefix);

    void setFileNameByUser(const std::string &name, const FileInfo &fileInfo);

    [[nodiscard]] std::string getFileName(const FileInfo &fileInfo) const;

   private:
    [[nodiscard]] std::string _determineMostCommonPrefix() const;

    void _replaceDefaultValues(const std::string &prefix);

    void _throwIfRequiredFileExists(
        const GeneralSettings &generalSettings,
        bool                   optimizeBeforeHessian
    ) const;

    void _register(const FileInfo &fileInfo);

    [[nodiscard]]
    std::vector<FileInfo> _getRequiredFiles(
        const GeneralSettings &generalSettings,
        bool                   optimizeBeforeHessian
    ) const;

    friend struct TestOutputFileSettings;
};

#endif   // SETTINGS__OUTPUT_FILE_SETTINGS_HPP
